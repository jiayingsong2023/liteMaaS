"""Measure the same resident split HTTP service with TCP and HIP IPC handoffs."""

import argparse
import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns
from urllib.request import Request, urlopen

import grpc
from google.protobuf.json_format import MessageToDict

from mini_pd_engine.remote import VERSION, runtime_pb2 as pb, runtime_pb2_grpc as rpc
from mini_pd_engine.remote.distributed import DeviceBudget, DistributedController
from mini_pd_engine.tokenizer import MODEL_ID, MODEL_REVISION, load_tokenizer

from run_baseline import exact_prompt


SHAPES = ((128, 32), (1024, 32), (3968, 16))
CASES = (
    ("1024+32/c1", 1, (SHAPES[1],)),
    ("1024+32/c2", 2, (SHAPES[1],)),
    ("1024+32/c4", 4, (SHAPES[1],)),
    ("3968+16/c4", 4, (SHAPES[2],)),
    ("mixed/c4", 4, (SHAPES[1], SHAPES[2])),
)
KV_MIB = 256
STAGING_MIB = 256
REQUEST_TIMEOUT = 120
IDLE = ("active_requests", "active_caches", "reserved_kv_bytes", "active_ipc_slabs", "ipc_slab_bytes")
COUNTERS = ("prefill_steps", "prefill_chunks", "decode_steps", "paged_decode_steps", "network_kv_bytes", "ipc_imports")


@asynccontextmanager
async def child(*args: str) -> AsyncIterator[asyncio.subprocess.Process]:
    process = await asyncio.create_subprocess_exec(sys.executable, *args)
    try:
        yield process
    finally:
        if process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 30)
            except TimeoutError:
                process.kill()
                await process.wait()
                raise


def http_get(url: str) -> int:
    with urlopen(url, timeout=2) as response:
        return response.status


def request(url: str, prompt: str, limit: int, expected_len: int) -> dict[str, object]:
    payload = json.dumps({
        "model": MODEL_ID, "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit, "temperature": 0,
    }).encode()
    call = Request(url + "/v1/chat/completions", payload, {"Content-Type": "application/json"})
    start = perf_counter_ns()
    with urlopen(call, timeout=REQUEST_TIMEOUT + 10) as response:
        data = response.read()
        end = perf_counter_ns()
    result = json.loads(data)
    usage = result["usage"]
    choice = result["choices"][0]
    assert usage["prompt_tokens"] == expected_len and 1 <= usage["completion_tokens"] <= limit
    assert choice["finish_reason"] in {"length", "stop"}
    return {
        "shape": f"{expected_len}+{limit}", "dispatch_ns": start, "completed_ns": end,
        "completion_tokens": usage["completion_tokens"], "finish_reason": choice["finish_reason"],
        "text": choice["message"]["content"],
    }


async def describe(addresses: tuple[str, str]) -> tuple[pb.Descriptor, ...]:
    async def endpoint(address: str) -> pb.Descriptor:
        async with grpc.aio.insecure_channel(address) as channel:
            return await rpc.ExecutorStub(channel).Describe(pb.DescribeRequest(protocol_version=VERSION), timeout=1)

    return tuple(await asyncio.gather(*(endpoint(address) for address in addresses)))


async def ready(addresses: tuple[str, str], process: asyncio.subprocess.Process) -> tuple[pb.Descriptor, ...]:
    async with asyncio.timeout(100):
        while process.returncode is None:
            try:
                return await describe(addresses)
            except grpc.aio.AioRpcError:
                await asyncio.sleep(0.2)
    raise RuntimeError(f"Executor pair exited with {process.returncode}")


async def idle(addresses: tuple[str, str], reference: tuple[pb.Descriptor, ...]) -> dict[str, object]:
    started = perf_counter_ns()
    async with asyncio.timeout(10):
        while True:
            current = await describe(addresses)
            assert all(not state.ipc_poisoned for state in current)
            if all(not getattr(state, field) for state in current for field in IDLE):
                end = perf_counter_ns()
                assert [(s.executor_epoch, s.free_kv_blocks) for s in current] == [
                    (s.executor_epoch, s.free_kv_blocks) for s in reference
                ]
                return {"wait_ms": (end - started) / 1e6, "workers": [
                    MessageToDict(s, preserving_proto_field_name=True, always_print_fields_with_no_presence=True)
                    for s in current
                ]}
            await asyncio.sleep(0.01)


def summarize(rows: list[dict]) -> dict[str, float]:
    elapsed = (max(r["completed_ns"] for r in rows) - min(r["dispatch_ns"] for r in rows)) / 1e9
    latencies = sorted((r["completed_ns"] - r["dispatch_ns"]) / 1e6 for r in rows)
    return {
        "requests_per_s": len(rows) / elapsed,
        "generated_tokens_per_s": sum(r["completion_tokens"] for r in rows) / elapsed,
        "p50_ms": median(latencies), "p95_ms": latencies[ceil(len(rows) * 0.95) - 1],
        "elapsed_s": elapsed,
    }


async def cancellation_probe(
    controller: DistributedController, prompts: dict[int, tuple[str, list[int]]], stop_at: int,
) -> dict[str, object]:
    async def generate(length: int, limit: int, cancel_at: int | None = None) -> dict[str, object]:
        tokens: list[int] = []
        reason = ""
        async with aclosing(controller.generate(
            prompts[length][1], max_new_tokens=limit, timeout=REQUEST_TIMEOUT,
        )) as events:
            async for event in events:
                tokens.append(event.token_id)
                reason = event.finish_reason
                if len(tokens) == cancel_at:
                    snapshot = await controller.describe()
                    live = {s.role: {field: getattr(s, field) for field in IDLE} for s in snapshot}
                    if snapshot[0].kv_transport == "hip-ipc":
                        assert all(s.active_ipc_slabs and s.ipc_slab_bytes for s in snapshot)
                    return {"tokens": tokens, "reason": reason, "live": live}
        return {"tokens": tokens, "reason": reason}

    cancelled, other = await asyncio.gather(generate(3968, 16, stop_at), generate(1024, 32))
    assert len(cancelled["tokens"]) == stop_at and cancelled["reason"] == ""
    assert other["reason"] in {"length", "stop"}
    return {"cancel_after": stop_at, "interrupted": cancelled, "concurrent_completion": other}


async def trial(
    args: argparse.Namespace, mode: str, prompts: dict[int, tuple[str, list[int]]],
) -> dict[str, object]:
    addresses = (f"127.0.0.1:{args.prefill_port}", f"127.0.0.1:{args.decode_port}")
    url = f"http://127.0.0.1:{args.http_port}"
    quotas = (8192, 5120, KV_MIB, KV_MIB, STAGING_MIB)
    budget_options = [piece for label, size in zip(("total", "fixed", "prefill-kv", "decode-kv", "staging"), quotas)
                      for piece in (f"--{label}-mib", str(size))]
    common = ("--model-dir", args.model_dir)
    async with child(
        "-m", "mini_pd_engine.remote.cli", *common, "serve-pair",
        "--prefill-port", str(args.prefill_port), "--decode-port", str(args.decode_port),
        "--kv-mib", str(KV_MIB), "--staging-mib", str(STAGING_MIB),
        "--prefill-chunk-tokens", "512", "--token-budget", "512", "--kv-transport", mode,
    ) as pair:
        before = await ready(addresses, pair)
        assert [s.role for s in before] == ["prefill", "decode"]
        assert all(s.kv_transport == mode for s in before)
        async with child(
            "-m", "mini_pd_engine.gateway", *common, "--prefill", addresses[0], "--decode", addresses[1],
            "--port", str(args.http_port), "--request-timeout", str(REQUEST_TIMEOUT), *budget_options,
        ) as gateway:
            async with asyncio.timeout(45):
                while gateway.returncode is None:
                    try:
                        assert await asyncio.to_thread(http_get, url + "/readyz") == 200
                        break
                    except OSError:
                        await asyncio.sleep(0.2)
                else:
                    raise RuntimeError(f"Gateway exited with {gateway.returncode}")

            for length, limit in SHAPES:
                await asyncio.to_thread(request, url, prompts[length][0], limit, length)
            await idle(addresses, before)
            warmed = await describe(addresses)
            results: dict[str, object] = {}
            for name, concurrency, shapes in (CASES[:1] if args.smoke else CASES):
                slots = asyncio.Semaphore(concurrency)

                async def work(length: int, limit: int) -> dict[str, object]:
                    async with slots:
                        return await asyncio.to_thread(request, url, prompts[length][0], limit, length)

                rows = await asyncio.gather(*(work(*shapes[i % len(shapes)]) for i in range(args.requests)))
                recovery = await idle(addresses, before)
                results[name] = {"rows": rows, "summary": summarize(rows), "recovery": recovery}
                print(f"{mode} {name} {json.dumps(summarize(rows))}", flush=True)

            after = await describe(addresses)
            delta = {role.role: {key: getattr(role, key) - getattr(old, key) for key in COUNTERS}
                     for role, old in zip(after, warmed)}
            assert delta["decode"]["prefill_steps"] == 0 and delta["prefill"]["decode_steps"] == 0
            total = args.requests * len(results)
            assert delta["decode"]["paged_decode_steps"] == delta["decode"]["decode_steps"] > 0
            if mode == "hip-ipc":
                assert delta["decode"]["ipc_imports"] == total
                assert delta["prefill"]["network_kv_bytes"] == delta["decode"]["network_kv_bytes"] == 0
            else:
                assert delta["prefill"]["network_kv_bytes"] == delta["decode"]["network_kv_bytes"] > 0
            budget = DeviceBudget(*(value * 1024**2 for value in quotas))
            probes = []
            async with DistributedController(*addresses, budget=budget, model_revision=MODEL_REVISION) as controller:
                for stop_at in (1, 2):
                    probe = await cancellation_probe(controller, prompts, stop_at)
                    probes.append({**probe, "recovery": await idle(addresses, before)})
            # The short fixture has shown output variation. Record it outside the timed matrix.
            diagnostic = []
            if not args.smoke:
                diagnostic = await asyncio.gather(*(
                    asyncio.to_thread(request, url, prompts[length][0], limit, length)
                    for length, limit in (SHAPES[0], SHAPES[2]) * 2
                ))
                await idle(addresses, before)
            return {
                "transport": mode, "supervisor_pid": pair.pid, "gateway_pid": gateway.pid,
                "scenarios": results, "cancellation": probes, "counter_delta": delta, "diagnostic": diagnostic,
            }


def parity(left: dict, right: dict) -> None:
    for name, scenario in left["scenarios"].items():
        for a, b in zip(scenario["rows"], right["scenarios"][name]["rows"], strict=True):
            assert all(a[key] == b[key] for key in ("shape", "finish_reason", "completion_tokens", "text")), name
    for a, b in zip(left["cancellation"], right["cancellation"], strict=True):
        assert a["concurrent_completion"] == b["concurrent_completion"]


async def run(args: argparse.Namespace) -> None:
    tokenizer = load_tokenizer(args.model_dir)
    prompts = {length: exact_prompt(tokenizer, length) for length, _ in SHAPES}
    report = {
        "schema": 1, "model_revision": MODEL_REVISION, "source_commit": args.source_commit,
        "requests_per_scenario": args.requests, "request_timeout_s": REQUEST_TIMEOUT,
        "kv_mib_per_worker": KV_MIB, "tcp_staging_mib": STAGING_MIB, "rounds": [],
        "prompt_sha256": {n: sha256(json.dumps(ids).encode()).hexdigest() for n, (_, ids) in prompts.items()},
    }
    reference = None
    for index in range(args.pairs):
        order = ("tcp", "hip-ipc") if index % 2 == 0 else ("hip-ipc", "tcp")
        pair = []
        report["rounds"].append(pair)
        for mode in order:
            result = await trial(args, mode, prompts)
            pair.append(result)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            if reference is not None:
                parity(reference, result)
            reference = result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-commit", default="")
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--requests", type=int, default=12)
    parser.add_argument("--prefill-port", type=int, default=55151)
    parser.add_argument("--decode-port", type=int, default=55152)
    parser.add_argument("--http-port", type=int, default=55180)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1 or args.requests < 1 or (not args.smoke and args.requests % 4):
        parser.error("requests must be positive and a multiple of four for the full matrix")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
