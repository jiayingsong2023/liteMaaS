"""Compare resident private and shared BF16 weights on a single ROCm GPU."""

import argparse
import asyncio
from contextlib import aclosing
import json
import os
from pathlib import Path
import signal
from statistics import median
import sys

from mini_pd_engine.remote.distributed import DeviceBudget, DistributedController
from mini_pd_engine.tokenizer import MODEL_REVISION, load_tokenizer

from run_baseline import exact_prompt
from run_resident_ipc import idle, ready


ADDRESSES = ("127.0.0.1:55351", "127.0.0.1:55352")
BUDGET = DeviceBudget(*(n * 1024**2 for n in (8192, 5120, 192, 192, 64)))
WEIGHT_BYTES = 988_065_536
SHAPES = ((1024, 32), (3968, 16))


async def samples(paths: dict[str, Path]) -> dict[str, list[int]]:
    values: dict[str, list[int]] = {key: [] for key in paths}
    for _ in range(12):
        for key, path in paths.items():
            values[key].append(int(path.read_text()))
        await asyncio.sleep(0.05)
    return values


def workers(pid: int) -> dict[str, int]:
    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    roles = {}
    for child in children:
        argv = Path(f"/proc/{child}/cmdline").read_bytes().split(b"\0")
        roles[argv[argv.index(b"--role") + 1].decode()] = int(child)
    assert roles.keys() == {"prefill", "decode"}
    return roles


async def trial(
    model_dir: str, shared: bool, prompts: dict[int, list[int]], paths: dict[str, Path], *, kill_decode: bool,
) -> dict[str, object]:
    initial = await samples(paths)
    command = [
        sys.executable, "-m", "mini_pd_engine.remote.cli", "--model-dir", model_dir, "serve-pair",
        "--kv-transport", "hip-ipc", "--kv-mib", "192", "--prefill-chunk-tokens", "512", "--token-budget", "512",
        "--prefill-port", ADDRESSES[0].split(":")[1], "--decode-port", ADDRESSES[1].split(":")[1],
    ]
    if shared:
        command.append("--share-weights")
    pair = await asyncio.create_subprocess_exec(*command, stdout=asyncio.subprocess.PIPE,
                                                 stderr=asyncio.subprocess.STDOUT, start_new_session=True)
    assert pair.stdout is not None
    log = asyncio.create_task(pair.stdout.read())
    try:
        before = await ready(ADDRESSES, pair)
        pids = workers(pair.pid)
        cold = await samples(paths)
        async with DistributedController(*ADDRESSES, budget=BUDGET, model_revision=MODEL_REVISION) as controller:
            async def generate(length: int, limit: int) -> dict[str, object]:
                tokens: list[int] = []
                reason = ""
                async with aclosing(controller.generate(prompts[length], max_new_tokens=limit)) as events:
                    async for event in events:
                        tokens.append(event.token_id)
                        reason = event.finish_reason
                assert reason in ("stop", "length")
                return {"shape": [length, limit], "tokens": tokens, "finish": reason}

            warmup = [await generate(*case) for case in SHAPES]
            outputs = await asyncio.gather(*(generate(*case) for case in SHAPES * 2))
            recovery = await idle(ADDRESSES, before)
            warm = await samples(paths)
            if kill_decode:
                os.kill(pids["decode"], signal.SIGKILL)
                assert await asyncio.wait_for(pair.wait(), 25) != 0
    finally:
        if pair.returncode is None:
            pair.terminate()
            try:
                await asyncio.wait_for(pair.wait(), 25)
            except TimeoutError:
                pair.kill()
                await pair.wait()
                raise
        service_log = (await asyncio.wait_for(log, 10)).decode()
    assert pair.returncode == (1 if kill_decode else 0), service_log
    assert all(not Path(f"/proc/{pid}").exists() for pid in pids.values()), service_log
    if shared:
        for stamp in (f"owner published {WEIGHT_BYTES}", f"prefill mapped {WEIGHT_BYTES}",
                      f"decode mapped {WEIGHT_BYTES}"):
            assert stamp in service_log, service_log
    assert "cannot close a HIP IPC slab" not in service_log
    final = await samples(paths)
    result = {
        "shared": shared, "weight_bytes": WEIGHT_BYTES, "decode_killed_after_drain": kill_decode,
        "pair_exit_code": pair.returncode, "worker_pids": pids,
        "warmup": warmup, "concurrent": outputs, "recovery": recovery,
        "memory_bytes": {"before": initial, "cold": cold, "warm": warm, "after": final},
        "service_log": service_log,
    }
    print(f"shared={shared} kill_decode={kill_decode} warm VRAM MiB={median(warm['vram'])/1024**2:.1f}", flush=True)
    return result


async def benchmark(args: argparse.Namespace) -> None:
    paths = {"vram": args.vram_file}
    if args.gtt_file is not None:
        paths["gtt"] = args.gtt_file
    tokenizer = load_tokenizer(args.model_dir)
    prompts = {length: exact_prompt(tokenizer, length)[1] for length, _ in SHAPES}
    runs = []
    report = {"model_revision": MODEL_REVISION, "kv_transport": "hip-ipc",
              "source_commit": args.source_commit, "trials": runs}
    for index, shared in enumerate((False, True, True, False, True, True)):
        run = await trial(args.model_dir, shared, prompts, paths, kill_decode=index == 4)
        runs.append(run)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        if index:
            assert run["warmup"] == runs[0]["warmup"] and run["concurrent"] == runs[0]["concurrent"]
    for phase in ("cold", "warm"):
        delta = [median(r["memory_bytes"][phase]["vram"]) - median(r["memory_bytes"]["before"]["vram"])
                 for r in runs[:4]]
        differences = (delta[0] - delta[1], delta[3] - delta[2])
        print(f"{phase} median VRAM savings {median(differences) / 1024**2:.2f} MiB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--vram-file", required=True, type=Path)
    parser.add_argument("--gtt-file", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-commit", default="")
    asyncio.run(benchmark(parser.parse_args()))


if __name__ == "__main__":
    main()
