from __future__ import annotations

import asyncio
import logging
from time import time
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, replace
from typing import TypeVar
from uuid import uuid4

import grpc
import torch
from transformers import Qwen2ForCausalLM

from ..executor import CapacityError, KVLayout, RuntimeStats, SharedExecutor, TokenEvent
from ..paged_cache import DEFAULT_BLOCK_SIZE
from .ipc import ResidentSlabs
from . import VERSION
from . import runtime_pb2 as pb
from . import runtime_pb2_grpc as rpc

T = TypeVar("T")


@dataclass(frozen=True)
class Failure:
    code: grpc.StatusCode
    detail: str


@dataclass
class Attempt:
    fingerprint: tuple[tuple[int, ...], int, int, int]
    deadline: float
    first: asyncio.Future[pb.PrefillResult | Failure]
    output: asyncio.Queue[pb.TokenEvent | Failure]
    local_id: str = ""
    state: str = "prefill"
    export_binding: tuple[str, str, str] | None = None
    exported_bytes: int = 0


class ExecutorService(rpc.ExecutorServicer):
    def __init__(
        self, loader: Callable[[], tuple[Qwen2ForCausalLM, tuple[int, ...]]],
        model_revision: str, output_queue_size: int, *, role: str = "hybrid",
        executor_id: str = "shared", cache_budget_bytes: int | None = None,
        staging_limit_bytes: int = 64 * 1024 * 1024,
        prefill_chunk_tokens: int | None = None, token_budget: int | None = None,
        kv_block_size: int = DEFAULT_BLOCK_SIZE,
        kv_transport: str = "tcp",
    ) -> None:
        if output_queue_size < 1:
            raise ValueError("output queue size must be positive")
        if role not in {"hybrid", "prefill", "decode"} or not executor_id or staging_limit_bytes < 1:
            raise ValueError("invalid executor descriptor")
        if role != "hybrid" and cache_budget_bytes is None:
            raise ValueError("distributed executors require an explicit KV budget")
        if kv_transport not in {"tcp", "hip-ipc"} or (kv_transport == "hip-ipc" and role == "hybrid"):
            raise ValueError("HIP IPC requires split loopback executors")
        self.role = role
        self.executor_id = executor_id
        self.cache_budget_bytes = cache_budget_bytes
        self.staging_limit_bytes = staging_limit_bytes
        self.prefill_chunk_tokens = prefill_chunk_tokens
        self.token_budget = token_budget
        self.kv_block_size = kv_block_size
        self.kv_transport = kv_transport
        self.slabs: ResidentSlabs | None = None
        self.ipc_imports = 0
        self.network_bytes = 0
        self.loader = loader
        self.model_revision = model_revision
        self.output_queue_size = output_queue_size
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="litemaas-gpu")
        self.lock = asyncio.Lock()
        self.wake = asyncio.Event()
        self.epoch = uuid4().hex
        self.attempts: dict[tuple[str, str], Attempt] = {}
        self.by_local: dict[str, Attempt] = {}
        self.stats = RuntimeStats(0, 0, 0, 0, 0, 0, 0)
        self.pump: asyncio.Task[None] | None = None

    async def gpu(self, action: Callable[[], T]) -> T:
        return await asyncio.get_running_loop().run_in_executor(self.worker, action)

    def _load(self) -> None:
        model, self.eos = self.loader()
        self.device = model.device
        self.vocab_size = model.config.vocab_size
        if self.kv_transport == "hip-ipc":
            assert self.cache_budget_bytes is not None
            self.slabs = ResidentSlabs(
                KVLayout.from_model(model), self.kv_block_size, self.device, self.cache_budget_bytes,
            )
        source = self.slabs if self.role == "prefill" else None
        self.engine = SharedExecutor(
            model, cache_budget_bytes=self.cache_budget_bytes, prefill_only=self.role == "prefill",
            prefill_chunk_tokens=self.prefill_chunk_tokens, token_budget=self.token_budget,
            kv_block_size=self.kv_block_size,
            prefill_cache_factory=source.prefill if source is not None else None,
            externally_held_bytes=self.slabs.externally_held_bytes if self.slabs is not None else None,
        )
        self.stats = self.engine.stats()
        layout = self.engine.kv_layout
        self.layout_id = f"bhsd-v1:{layout.num_layers}:{layout.num_key_value_heads}:{layout.head_dim}:{layout.dtype}"
        if self.device.type == "cuda":
            props = torch.cuda.get_device_properties(self.device)
            self.physical_device_id = str(props.uuid)
        else:
            self.physical_device_id = "cpu"

    async def start(self) -> None:
        await self.gpu(self._load)
        self.pump = asyncio.create_task(self._pump())

    async def close_requests(self) -> None:
        if self.pump is not None:
            self.pump.cancel()
            await asyncio.gather(self.pump, return_exceptions=True)
            async with self.lock:
                for attempt in tuple(self.by_local.values()):
                    await self._cancel(attempt, Failure(grpc.StatusCode.UNAVAILABLE, "executor stopped"))

    @staticmethod
    async def _version(version: int, context: grpc.aio.ServicerContext) -> None:
        if version != VERSION:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "unsupported protocol version")

    async def _key(self, key: pb.AttemptKey, context: grpc.aio.ServicerContext) -> tuple[str, str]:
        await self._version(key.protocol_version, context)
        if key.executor_epoch != self.epoch:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "stale executor epoch")
        if any(not 1 <= len(value) <= 128 for value in (key.request_id, key.attempt_id)):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "invalid request or attempt ID")
        return key.request_id, key.attempt_id

    async def Describe(self, request: pb.DescribeRequest, context: grpc.aio.ServicerContext) -> pb.Descriptor:
        await self._version(request.protocol_version, context)
        return pb.Descriptor(
            executor_id=self.executor_id, executor_epoch=self.epoch, model_revision=self.model_revision,
            role=self.role, layout_id=self.layout_id, cache_budget_bytes=self.cache_budget_bytes or 0,
            staging_limit_bytes=self.staging_limit_bytes, physical_device_id=self.physical_device_id,
            kv_bytes_per_token=self.engine.kv_bytes_per_token,
            kv_block_size=self.engine.kv_block_size,
            kv_transport=self.kv_transport if self.role != "hybrid" else "",
            active_ipc_slabs=len(self.slabs.leases) if self.slabs is not None else 0,
            ipc_slab_bytes=self.slabs.bytes if self.slabs is not None else 0,
            ipc_imports=self.ipc_imports,
            ipc_poisoned=self.slabs.poisoned if self.slabs is not None else False,
            paged_decode_enabled=True,
            prefill_chunk_limit=self.engine.prefill_chunk_limit, decode_burst_limit=self.engine.decode_burst_limit,
            **asdict(replace(self.stats, network_kv_bytes=self.network_bytes)),
        )

    def _submit(self, attempt: Attempt) -> tuple[str, RuntimeStats]:
        ids, limit, _, _ = attempt.fingerprint
        tensor = torch.tensor([ids], dtype=torch.long, device=self.device)
        local_id = self.engine.submit(tensor, max_new_tokens=limit, eos_token_ids=self.eos, defer_decode=True)
        return local_id, self.engine.stats()

    async def SubmitPrefill(self, request: pb.PrefillRequest, context: grpc.aio.ServicerContext) -> pb.PrefillResult:
        key = await self._key(request.key, context)
        if self.role == "decode":
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "decode executor does not run prompt prefill")
        ids = tuple(request.prompt_ids)
        fingerprint = ids, request.max_new_tokens, request.budget_ms, request.deadline_unix_ms
        remaining = request.deadline_unix_ms / 1000 - time()
        if remaining <= 0:
            await context.abort(grpc.StatusCode.DEADLINE_EXCEEDED, "attempt deadline exceeded")
        if (not 1 <= len(ids) <= 4096 or not 1 <= request.max_new_tokens <= 128
                or not 1 <= request.budget_ms <= 300_000 or remaining > request.budget_ms / 1000 + 0.25 or max(ids) >= self.vocab_size):
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "invalid prompt, generation limit or deadline")
        attempt = self.attempts.get(key)
        owner = attempt is None
        if attempt is None:
            if len(self.attempts) >= 256:
                await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, "attempt table is full")
            loop = asyncio.get_running_loop()
            attempt = Attempt(
                fingerprint, loop.time() + min(remaining, request.budget_ms / 1000),
                loop.create_future(), asyncio.Queue(self.output_queue_size),
            )
            self.attempts[key] = attempt
            admit = asyncio.create_task(self._admit(attempt))
        elif attempt.fingerprint != fingerprint:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "attempt already bound to different inputs")

        try:
            if owner:
                await asyncio.shield(admit)
            result = await asyncio.shield(attempt.first)
        except asyncio.CancelledError:
            if owner:
                await self._cancel_rpc(attempt)
            raise
        if isinstance(result, Failure):
            await context.abort(result.code, result.detail)
        return result

    async def _admit(self, attempt: Attempt) -> None:
        async with self.lock:
            if attempt.state != "prefill":
                return
            try:
                attempt.local_id, self.stats = await self.gpu(lambda: self._submit(attempt))
            except CapacityError as error:
                self._fail(attempt, Failure(grpc.StatusCode.RESOURCE_EXHAUSTED, str(error)), "failed")
            except ValueError as error:
                self._fail(attempt, Failure(grpc.StatusCode.INVALID_ARGUMENT, str(error)), "failed")
            except Exception:
                logging.exception("failed to admit inference request")
                self._fail(attempt, Failure(grpc.StatusCode.INTERNAL, "executor failed to admit request"), "failed")
            else:
                self.by_local[attempt.local_id] = attempt
                self.wake.set()

    async def SubmitDecode(
        self, request: pb.DecodeRequest, context: grpc.aio.ServicerContext,
    ) -> AsyncIterator[pb.TokenEvent]:
        key = await self._key(request.key, context)
        if self.role == "prefill":
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "prefill executor does not run decode")
        attempt = self.attempts.get(key)
        if attempt is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, "unknown attempt")
        if not attempt.first.done():
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "prefill is pending")
        first = attempt.first.result()
        if isinstance(first, Failure):
            yield pb.TokenEvent(status=attempt.state)
            return
        if request.cache_ref != first.cache_ref or request.first_token_id != first.first_token.token_id:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "attempt does not match the committed cache and T1")
        if attempt.state == "decode":
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, "already_started")
        if attempt.state != "ready":
            yield pb.TokenEvent(status=attempt.state)
            return
        attempt.state = "decode"
        try:
            async with self.lock:
                if attempt.state == "decode":
                    await self.gpu(lambda: self.engine.resume_decode(attempt.local_id))
                    self.wake.set()
            while True:
                event = await attempt.output.get()
                if isinstance(event, Failure):
                    await context.abort(event.code, event.detail)
                yield event
                if event.finish_reason:
                    return
        finally:
            if attempt.state == "decode":
                await self._cancel_rpc(attempt)

    async def Cancel(self, request: pb.CancelRequest, context: grpc.aio.ServicerContext) -> pb.CancelResult:
        attempt = self.attempts.get(await self._key(request.key, context))
        if attempt is None:
            await context.abort(grpc.StatusCode.NOT_FOUND, "unknown attempt")
        await asyncio.shield(self._cancel_rpc(attempt))
        return pb.CancelResult(status=attempt.state)

    def _fail(self, attempt: Attempt, error: Failure, state: str) -> None:
        attempt.state = state
        self.by_local.pop(attempt.local_id, None)
        if not attempt.first.done():
            attempt.first.set_result(error)
        while not attempt.output.empty():
            attempt.output.get_nowait()
        attempt.output.put_nowait(error)

    def _cancel_local(self, request_id: str) -> RuntimeStats:
        self.engine.cancel(request_id)
        return self.engine.stats()

    async def _cancel(self, attempt: Attempt, error: Failure, state: str = "cancelled") -> None:
        if attempt.state in {"prefill", "ready", "decode"}:
            if attempt.local_id:
                self.stats = await self.gpu(lambda: self._cancel_local(attempt.local_id))
            self._fail(attempt, error, state)

    async def _cancel_rpc(self, attempt: Attempt) -> None:
        async with self.lock:
            await self._cancel(attempt, Failure(grpc.StatusCode.CANCELLED, "attempt cancelled"))

    def _step(self) -> tuple[TokenEvent | None, pb.CacheRef | None, RuntimeStats, bool]:
        event = self.engine.advance()
        ref = None
        if event is not None and event.token_index == 1 and event.finish_reason is None:
            cached = self.engine.parked_ref(event.request_id)
            ref = pb.CacheRef(
                local_request_id=cached.request_id, local_attempt_id=cached.attempt_id,
                cache_id=cached.cache_id, executor_id=self.executor_id,
                executor_epoch=self.epoch, owner=cached.owner, version=cached.version,
            )
        return event, ref, self.engine.stats(), self.engine.has_work()

    async def _pump(self) -> None:
        while True:
            try:
                await asyncio.wait_for(self.wake.wait(), timeout=0.05)
            except TimeoutError:
                pass
            self.wake.clear()
            async with self.lock:
                now = asyncio.get_running_loop().time()
                for key, attempt in tuple(self.attempts.items()):
                    if now >= attempt.deadline:
                        await self._cancel(
                            attempt, Failure(grpc.StatusCode.DEADLINE_EXCEEDED, "attempt deadline exceeded"),
                            "timed_out",
                        )
                    if now >= attempt.deadline + 5:
                        del self.attempts[key]
                if not any(a.state in {"prefill", "decode"} for a in self.by_local.values()):
                    continue
                try:
                    event, ref, self.stats, runnable = await self.gpu(self._step)
                except Exception:
                    logging.exception("executor step failed")
                    for attempt in tuple(self.by_local.values()):
                        await self._cancel(attempt, Failure(grpc.StatusCode.INTERNAL, "model step failed"), "failed")
                    continue
                if runnable:
                    self.wake.set()
                if event is None:
                    continue
                attempt = self.by_local[event.request_id]
                if asyncio.get_running_loop().time() >= attempt.deadline:
                    await self._cancel(
                        attempt, Failure(grpc.StatusCode.DEADLINE_EXCEEDED, "attempt deadline exceeded"),
                        "timed_out",
                    )
                    continue
                reply = pb.TokenEvent(
                    token_id=event.token_id, token_index=event.token_index,
                    finish_reason=event.finish_reason or "",
                )
                if event.token_index == 1:
                    attempt.first.set_result(pb.PrefillResult(first_token=reply, cache_ref=ref))
                    attempt.state = "finished" if event.finish_reason else "ready"
                elif attempt.output.full():
                    await self._cancel(
                        attempt, Failure(grpc.StatusCode.RESOURCE_EXHAUSTED, "client stream too slow"),
                        "failed",
                    )
                    continue
                else:
                    attempt.output.put_nowait(reply)
                    if event.finish_reason:
                        attempt.state = "finished"
                if attempt.state == "finished":
                    del self.by_local[event.request_id]


@dataclass(frozen=True)
class Endpoint:
    address: str


@asynccontextmanager
async def serve(
    address: str,
    loader: Callable[[], tuple[Qwen2ForCausalLM, tuple[int, ...]]],
    *,
    model_revision: str,
    output_queue_size: int = 8,
    role: str = "hybrid",
    executor_id: str = "shared",
    data_address: str = "127.0.0.1:0",
    cache_budget_bytes: int | None = None,
    staging_limit_bytes: int = 64 * 1024 * 1024,
    allow_pod_ingress: bool = False,
    prefill_chunk_tokens: int | None = None,
    token_budget: int | None = None,
    kv_block_size: int = DEFAULT_BLOCK_SIZE,
    kv_transport: str = "tcp",
) -> AsyncIterator[Endpoint]:
    host, colon, _ = address.rpartition(":")
    pod_bind = allow_pod_ingress and host == "0.0.0.0" and role == "hybrid"
    if not colon or (host not in {"127.0.0.1", "[::1]"} and not pod_bind):
        raise ValueError("use loopback or explicitly enable IPv4 Pod ingress for a hybrid executor")
    from .transfer import TransferService

    service = ExecutorService(
        loader, model_revision, output_queue_size, role=role, executor_id=executor_id,
        cache_budget_bytes=cache_budget_bytes, staging_limit_bytes=staging_limit_bytes,
        prefill_chunk_tokens=prefill_chunk_tokens, token_budget=token_budget,
        kv_block_size=kv_block_size,
        kv_transport=kv_transport,
    )
    transfer = TransferService(service)
    server = grpc.aio.server(options=(("grpc.max_receive_message_length", 65536),), maximum_concurrent_rpcs=64)
    rpc.add_ExecutorServicer_to_server(service, server)
    if role != "hybrid":
        rpc.add_KVTransferServicer_to_server(transfer, server)
    try:
        port = server.add_insecure_port(address)
        await service.start()
        if role == "decode":
            await transfer.start(data_address)
        await server.start()
        yield Endpoint(f"{host}:{port}")
    finally:
        await server.stop(0)
        try:
            await service.close_requests()
        finally:
            try:
                await transfer.close()
            finally:
                await asyncio.to_thread(service.worker.shutdown)
