"""Compare single-GPU HIP IPC and the existing TCP KV handoff."""

import argparse
import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
import json
from pathlib import Path
import select
import subprocess
import sys
from time import perf_counter_ns

from mini_pd_engine.ipc_experiment import run_hip_ipc
from mini_pd_engine.remote import VERSION, runtime_pb2 as pb
from mini_pd_engine.remote.distributed import DeviceBudget, DistributedController
from mini_pd_engine.tokenizer import MODEL_REVISION, load_tokenizer
from run_baseline import exact_prompt, vram_samples


@contextmanager
def _tcp_worker(role: str, model_dir: str | None, kv_mib: int) -> Iterator[str]:
    command = [sys.executable, "-m", "mini_pd_engine.remote.cli"]
    if model_dir is not None:
        command.extend(("--model-dir", model_dir))
    command.extend((
        "serve", "--listen", "127.0.0.1:0", "--role", role, "--kv-mib", str(kv_mib),
        "--staging-mib", "128", "--prefill-chunk-tokens", "512", "--token-budget", "512",
    ))
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        try:
            if not select.select([process.stdout], [], [], 45)[0]:
                raise TimeoutError(f"TCP {role} executor did not start")
            address = process.stdout.readline().strip()
            if not address.startswith("127.0.0.1:"):
                raise RuntimeError(f"TCP {role} executor did not publish a loopback address")
            yield address
        finally:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)


async def _tcp_generate(source: str, target: str, ids: tuple[int, ...], limit: int, kv_mib: int) -> dict:
    mib = 1024**2
    budget = DeviceBudget(8192 * mib, 5120 * mib, kv_mib * mib, kv_mib * mib, 128 * mib)
    async with DistributedController(source, target, budget=budget, model_revision=MODEL_REVISION) as client:
        original = client.source_transfer.ExportCache
        started = exported = second = None

        async def observe_export(request: pb.ExportCacheRequest, *, timeout: float) -> pb.ExportResult:
            nonlocal started, exported
            started = perf_counter_ns()
            result = await original(request, timeout=timeout)
            exported = perf_counter_ns()
            return result

        client.source_transfer.ExportCache = observe_export
        events = []
        async for event in client.generate(ids, max_new_tokens=limit, timeout=45):
            if event.token_index == 2:
                second = perf_counter_ns()
            events.append(event)
        descriptor = pb.DescribeRequest(protocol_version=VERSION)
        prefill, decode = await asyncio.gather(
            client.prefill.stub.Describe(descriptor), client.decode.stub.Describe(descriptor),
        )
        if started is None or exported is None or second is None:
            raise RuntimeError("TCP comparison requires at least one Decode token")
        if (prefill.network_kv_bytes != decode.network_kv_bytes or decode.prefill_steps
                or decode.decode_steps != decode.paged_decode_steps
                or any(d.active_requests or d.active_caches or d.reserved_kv_bytes for d in (prefill, decode))):
            raise RuntimeError("unexpected TCP transfer, fallback or resource counters")
        return {
            "token_ids": [event.token_id for event in events], "finish": events[-1].finish_reason,
            "export_rpc_ns": exported - started, "export_rpc_to_t2_ns": second - started,
            "host_kv_payload_bytes": prefill.network_kv_bytes, "kv_budget_bytes_per_worker": kv_mib * mib,
            "kv_slab_bytes_per_worker": decode.free_kv_blocks * decode.kv_block_size * decode.kv_bytes_per_token,
            "destination_paged_decode_steps": decode.paged_decode_steps,
            "free_pages_after": [prefill.free_kv_blocks, decode.free_kv_blocks],
        }


def run_tcp(model_dir: str | None, ids: tuple[int, ...], limit: int, kv_mib: int) -> dict:
    with _tcp_worker("prefill", model_dir, kv_mib) as source, _tcp_worker("decode", model_dir, kv_mib) as target:
        return asyncio.run(_tcp_generate(source, target, ids, limit, kv_mib))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument(
        "--action", choices=("decode", "cancel", "cancel-after-t2", "kill-importer", "lose-close-ack"),
        default="decode",
    )
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--transport", choices=("ipc", "tcp", "paired"), default="ipc")
    parser.add_argument("--warmup-pairs", type=int, default=0)
    parser.add_argument("--tcp-kv-mib", type=int, default=128)
    parser.add_argument("--source-commit", help="Report the source commit when Git is unavailable")
    parser.add_argument("--vram-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1 or args.warmup_pairs < 0 or not 1 <= args.tcp_kv_mib <= 128:
        parser.error("invalid rounds, warmup count or TCP KV pool size")
    if args.transport != "ipc" and args.action != "decode":
        parser.error("fault actions apply to the IPC experiment")
    if args.transport != "paired" and args.warmup_pairs:
        parser.error("warmup pairs apply to the paired experiment")
    tokenizer = load_tokenizer(args.model_dir)
    ids = tuple(exact_prompt(tokenizer, args.length)[1])
    runs = []
    reference = None
    mismatches = []
    for index in range(-args.warmup_pairs, args.rounds):
        order = (args.transport,)
        if args.transport == "paired":
            order = ("ipc", "tcp") if index % 2 == 0 else ("tcp", "ipc")
        for method in order:
            with vram_samples(args.vram_file) as samples:
                if method == "ipc":
                    result = run_hip_ipc(args.model_dir, ids, args.limit, action=args.action)
                else:
                    result = run_tcp(args.model_dir, ids, args.limit, args.tcp_kv_mib)
            result.update(
                transport=method, pair=index + 1, warmup=index < 0, vram_samples=samples,
                whole_device_peak_bytes=max((value for _, value in samples), default=None),
            )
            if args.transport == "paired":
                output = result["importer"] if method == "ipc" else result
                signature = (output["token_ids"], output["finish"])
                if reference is None:
                    reference = signature
                elif signature != reference:
                    mismatches.append({"transport": method, "pair": index + 1})
            runs.append(result)
            phase = "warmup" if index < 0 else "measured"
            print(f"{method} {args.action} {phase} pair {index + 1} complete", flush=True)
    report = {
        "source_commit": args.source_commit or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip(),
        "prompt_token_ids": ids, "max_new_tokens": args.limit, "transport": args.transport, "runs": runs,
        "output_mismatches": mismatches,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
