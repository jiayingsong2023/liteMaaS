"""A supervised, one-request HIP IPC handoff between local ROCm workers."""

import multiprocessing as mp
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from multiprocessing.connection import Connection
import os
import select
import signal
from time import monotonic, perf_counter_ns
from uuid import uuid4

import torch
from transformers import Qwen2ForCausalLM

from .engine import append_prefill_chunk, finish_prefill, paged_decode_step
from .hip_ipc import HipIpcSlab
from .model import load_model
from .paged_cache import DEFAULT_BLOCK_SIZE, BlockPool, PagedCache
from .tokenizer import MODEL_REVISION


@dataclass(frozen=True)
class _Request:
    model_dir: str | None
    prompt_ids: tuple[int, ...]
    limit: int
    epoch: str

    @property
    def max_tokens(self) -> int:
        return len(self.prompt_ids) + self.limit


def _manifest(request: _Request, model: Qwen2ForCausalLM) -> dict:
    config = model.config
    pages = (request.max_tokens + DEFAULT_BLOCK_SIZE - 1) // DEFAULT_BLOCK_SIZE
    return {
        "epoch": request.epoch, "model_revision": MODEL_REVISION, "dtype": "bfloat16",
        "device_uuid": str(torch.cuda.get_device_properties(model.device).uuid),
        "prompt_tokens": len(request.prompt_ids), "output_limit": request.limit,
        "shape": (config.num_hidden_layers, 2, config.num_key_value_heads, pages, DEFAULT_BLOCK_SIZE, 64),
    }


def _pool(storage: torch.Tensor) -> BlockPool:
    layers, _, heads, capacity, size, channels = storage.shape
    return BlockPool(
        capacity=capacity, block_size=size, num_layers=layers, num_kv_heads=heads,
        head_dim=channels, dtype=storage.dtype, device=storage.device, storage=storage,
    )


def _load(request: _Request) -> Qwen2ForCausalLM:
    torch.cuda.init()
    model, _ = load_model(request.model_dir, "rocm")
    torch.cuda.set_device(model.device)
    torch.cuda.reset_peak_memory_stats(model.device)
    return model


def _receive(connection: Connection, deadline: float, expected: str) -> dict:
    if not connection.poll(max(0.0, deadline - monotonic())):
        raise TimeoutError(f"HIP IPC worker did not report {expected}")
    try:
        message = connection.recv()
    except EOFError as error:
        raise RuntimeError(f"HIP IPC worker exited before reporting {expected}") from error
    if message["kind"] != expected:
        raise RuntimeError(f"HIP IPC expected {expected}, got {message['kind']}")
    return message


@torch.inference_mode()
def _exporter(connection: Connection, request: _Request, peer_pid: int) -> None:
    # This descriptor binds the intended importer before a handle can be sent.
    # Unlike a bare PID, it remains valid after the importer exits.
    with connection:
        peer = os.pidfd_open(peer_pid)
        try:
            model = _load(request)
            if any(not isinstance(token, int) or not 0 <= token < model.config.vocab_size
                   for token in request.prompt_ids):
                raise ValueError("IPC prompt contains a token outside the model vocabulary")
            manifest = _manifest(request, model)
            slab = HipIpcSlab(manifest["shape"], model.device)
            storage = slab.tensor()
            storage.zero_()
            cache = PagedCache(_pool(storage), request.max_tokens)
            ids = torch.tensor([request.prompt_ids], dtype=torch.long, device=model.device)
            started = perf_counter_ns()
            for offset in range(0, ids.shape[1], 512):
                chunk = ids[:, offset : offset + 512]
                if offset + chunk.shape[1] == ids.shape[1]:
                    token, _ = finish_prefill(model, chunk, cache, offset)
                else:
                    append_prefill_chunk(model, chunk, cache, offset)
            first = int(token.item())
            if first in model.generation_config.eos_token_id:
                raise ValueError("the IPC experiment requires a nonterminal first token")
            prefill_done = perf_counter_ns()
            handle = slab.export_handle()
            published = perf_counter_ns()
            try:
                connection.send({
                    "kind": "offer", "manifest": manifest, "first": first, "handle": handle,
                    "prefill_ns": prefill_done - started, "published_ns": published,
                    "handle_export_ns": published - prefill_done,
                })
            finally:
                # Failed publication may still leave the peer with a usable handle.
                select.select([peer], [], [])
            try:
                disposition = connection.recv()
            except EOFError:
                disposition = None

            explicitly_closed = disposition == {"kind": "closed", "epoch": request.epoch}
            changed = None
            if explicitly_closed:
                page, inner = divmod(len(request.prompt_ids), DEFAULT_BLOCK_SIZE)
                changed = bool(torch.count_nonzero(storage[:, :, :, page, inner]).item())
            cache.close()
            del cache, storage
            if explicitly_closed:
                slab.close()
            # A killed importer cannot attest to an explicit close. End this exporter
            # after the pidfd fence and retire the allocation with its HIP context.
            connection.send({
                "kind": "released", "explicit_free": explicitly_closed,
                "retired_with_exporter": not explicitly_closed, "importer_exit_observed": True,
                "new_slot_written_in_place": changed, "hip_allocation_bytes": slab.nbytes,
                "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(model.device),
            })
        finally:
            os.close(peer)


def _decode_import(
    model: Qwen2ForCausalLM, cache: PagedCache, first: int, limit: int, *, cancel_after_t2: bool,
    on_t2: Callable[[int], None] | None = None,
) -> tuple[list[int], str, int]:
    output = [first]
    token = torch.tensor([[first]], dtype=torch.long, device=model.device)
    second_ns = 0
    finish = "length"
    while len(output) < limit:
        token, _ = paged_decode_step(model, token, cache, int(cache.get_seq_length()))
        token_id = int(token.item())
        if not second_ns:
            second_ns = perf_counter_ns()
            if on_t2 is not None:
                on_t2(second_ns)
        output.append(token_id)
        if token_id in model.generation_config.eos_token_id:
            finish = "stop"
            break
        if cancel_after_t2:
            finish = "cancelled"
            break
    return output, finish, second_ns


@torch.inference_mode()
def _importer(connection: Connection, request: _Request) -> None:
    with connection:
        model = _load(request)
        expected = _manifest(request, model)
        connection.send({"kind": "ready"})
        offer = connection.recv()
        first = offer["first"]
        eos = model.generation_config.eos_token_id
        if (offer["kind"] != "offer" or offer["manifest"] != expected
                or not isinstance(first, int) or not 0 <= first < model.config.vocab_size or first in eos):
            raise ValueError("IPC offer does not match the local request and model")

        importing = perf_counter_ns()
        slab = HipIpcSlab(expected["shape"], model.device, handle=offer["handle"])
        storage = cache = None
        try:
            storage = slab.tensor()
            cache = PagedCache.adopt_prefix(_pool(storage), request.max_tokens, len(request.prompt_ids))
            mapped = perf_counter_ns()
            connection.send({"kind": "mapped", "mapped_ns": mapped, "map_ns": mapped - importing})
            action = connection.recv()
            output = [first]
            second_ns = None
            finish = "cancelled"
            if action in {"decode", "cancel-after-t2"}:
                output, finish, second_ns = _decode_import(
                    model, cache, first, request.limit, cancel_after_t2=action == "cancel-after-t2",
                    on_t2=lambda when: connection.send({"kind": "t2", "worker_ns": when, "epoch": request.epoch}),
                )
            elif action != "cancel":
                raise ValueError("unexpected action for the IPC importer")
        finally:
            if cache is not None:
                cache.close()
            del cache, storage
            slab.close()
        connection.send({
            "kind": "closed", "epoch": request.epoch, "finish": finish, "token_ids": output,
            "second_ns": second_ns, "closed_ns": perf_counter_ns(),
            "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(model.device),
        })


def _stop(process: mp.process.BaseProcess) -> None:
    if process.pid is not None:
        if process.is_alive():
            process.kill()
        process.join(10)
        if process.is_alive():
            raise RuntimeError("IPC worker has not exited")


def run_hip_ipc(
    model_dir: str | None, prompt_ids: tuple[int, ...], limit: int, *,
    action: str = "decode", timeout: float = 90,
) -> dict:
    """Run once on the same device, with no shareable endpoint or reusable mapping."""
    if not prompt_ids or not 2 <= limit <= 128 or len(prompt_ids) + limit > 4096:
        raise ValueError("invalid IPC experiment context or output limit")
    if (action not in {"decode", "cancel", "cancel-after-t2", "kill-importer", "lose-close-ack"}
            or not isfinite(timeout) or timeout <= 0):
        raise ValueError("invalid IPC experiment action or timeout")
    if not hasattr(os, "pidfd_open"):
        raise RuntimeError("the IPC experiment requires Linux pidfd support")

    request = _Request(model_dir, prompt_ids, limit, uuid4().hex)
    context = mp.get_context("spawn")
    import_parent, import_child = context.Pipe()
    export_parent, export_child = context.Pipe()
    importer = context.Process(target=_importer, args=(import_child, request))
    exporter = None
    deadline = monotonic() + timeout
    with import_parent, import_child, export_parent, export_child:
        try:
            importer.start()
            import_child.close()
            assert importer.pid is not None
            exporter = context.Process(target=_exporter, args=(export_child, request, importer.pid))
            exporter.start()
            export_child.close()
            _receive(import_parent, deadline, "ready")
            offer = _receive(export_parent, deadline, "offer")
            forwarded_ns = perf_counter_ns()
            import_parent.send(offer)
            mapped = _receive(import_parent, deadline, "mapped")
            if not exporter.is_alive() or export_parent.poll():
                raise RuntimeError("exporter did not retain the allocation while mapped")

            closed = None
            received_t2_ns = None
            if action == "kill-importer":
                _stop(importer)
                if importer.exitcode != -signal.SIGKILL:
                    raise RuntimeError("importer did not terminate via the injected SIGKILL")
            else:
                import_parent.send("decode" if action == "lose-close-ack" else action)
                if action != "cancel":
                    t2 = _receive(import_parent, deadline, "t2")
                    received_t2_ns = perf_counter_ns()
                    if t2["epoch"] != request.epoch:
                        raise RuntimeError("IPC T2 has a stale epoch")
                closed = _receive(import_parent, deadline, "closed")
                if closed["epoch"] != request.epoch:
                    raise RuntimeError("IPC close acknowledgement has a stale epoch")
                importer.join(max(0.0, deadline - monotonic()))
                if importer.exitcode != 0:
                    raise RuntimeError("IPC importer did not exit cleanly after close")
            if closed is None or action == "lose-close-ack":
                export_parent.send({"kind": "retire"})
            else:
                export_parent.send({"kind": "closed", "epoch": request.epoch})
            released = _receive(export_parent, deadline, "released")
            exporter.join(max(0.0, deadline - monotonic()))
            if exporter.exitcode != 0:
                raise RuntimeError("IPC exporter did not exit cleanly")
            graceful = action not in {"kill-importer", "lose-close-ack"}
            if released["explicit_free"] != graceful or released["retired_with_exporter"] == graceful:
                raise RuntimeError("IPC release did not respect the importer close confirmation")
            if graceful and released["new_slot_written_in_place"] != (action != "cancel"):
                raise RuntimeError("source slab did not contain the expected importer writes")
        finally:
            # Maintain teardown order even on timeouts and unexpected exceptions.
            _stop(importer)
            export_parent.close()
            if exporter is not None:
                if exporter.pid is not None:
                    exporter.join(5)
                _stop(exporter)

    return {
        "action": action, "importer_exitcode": importer.exitcode, "exporter_exitcode": exporter.exitcode,
        "prompt_tokens": len(prompt_ids), "manifest": offer["manifest"],
        "host_kv_payload_bytes": 0, "handle_bytes": len(offer["handle"]),
        "prefill_ns": offer["prefill_ns"], "handle_export_ns": offer["handle_export_ns"],
        "publish_to_mapping_ns": mapped["mapped_ns"] - offer["published_ns"], "map_ns": mapped["map_ns"],
        "publish_to_t2_ns": None if closed is None or closed["second_ns"] is None
        else closed["second_ns"] - offer["published_ns"],
        "supervisor_offer_to_t2_ns": None if received_t2_ns is None else received_t2_ns - forwarded_ns,
        "importer": closed, "exporter": released,
    }
