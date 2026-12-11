"""Compare text-only Qwen4 Q4_K_M inference with llama.cpp on fixed token IDs."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from threading import Event, Thread
from time import perf_counter_ns, sleep
from typing import Iterator
from urllib.error import URLError
from urllib.request import Request, urlopen

import torch
import transformers

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import generate, load_reference


PROMPTS = ((100, 1200, 456, 25), (9707, 11, 1268, 527, 499, 30), (100, 1200, 456, 25) * 8)
OUTPUT = 8


@contextmanager
def sample_memory(path: Path) -> Iterator[dict[str, object]]:
    rows: list[list[int]] = []
    done = Event()

    def sample() -> None:
        while not done.is_set():
            available = next(line for line in Path("/proc/meminfo").read_text().splitlines()
                             if line.startswith("MemAvailable:"))
            rows.append([perf_counter_ns(), int(path.read_text()), int(available.split()[1]) * 1024])
            done.wait(0.05)

    thread = Thread(target=sample)
    thread.start()
    result: dict[str, object] = {}
    try:
        yield result
    finally:
        done.set()
        thread.join()
        if not rows:
            raise RuntimeError("memory sampling failed")
        result.update(
            sample_columns=["clock_ns", "device_vram_used_bytes", "host_mem_available_bytes"],
            samples=rows, peak_device_vram_bytes=max(row[1] for row in rows),
            minimum_host_available_bytes=min(row[2] for row in rows),
            initial_device_vram_bytes=rows[0][1],
        )


def get_llama(
    args: argparse.Namespace, *, prompts: tuple[tuple[int, ...], ...] = PROMPTS,
    output_tokens: int = OUTPUT, warmup_rounds: int = 0,
) -> dict[str, object]:
    address = f"http://127.0.0.1:{args.port}"
    context_tokens = getattr(args, "context_tokens", 4096)
    command = [
        str(args.llama_server.resolve()), "-m", str(args.model.resolve()), "-ngl", "999",
        "-c", str(context_tokens), "--parallel", "1", "--host", "127.0.0.1", "--port", str(args.port),
        "--spec-type", "none",
    ]
    log = args.output.with_suffix(".llama.log")
    measurements = []
    with sample_memory(args.vram_file) as memory, log.open("wb") as stream:
        start = perf_counter_ns()
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        try:
            while perf_counter_ns() - start < 180 * 10**9 and process.poll() is None:
                try:
                    with urlopen(address + "/health", timeout=2):
                        break
                except URLError:
                    sleep(0.25)
            else:
                raise RuntimeError(f"llama.cpp failed to become ready; see {log}")
            ready_ns = perf_counter_ns() - start
            for ids in prompts:
                for trial in range(warmup_rounds + args.rounds):
                    body = json.dumps({
                        "prompt": ids, "n_predict": output_tokens, "temperature": 0,
                        "ignore_eos": True, "return_tokens": True, "cache_prompt": False,
                    }).encode()
                    request = Request(address + "/completion", body, {"Content-Type": "application/json"})
                    start = perf_counter_ns()
                    with urlopen(request, timeout=max(120, context_tokens // 128)) as response:
                        result = json.load(response)
                    timings = result["timings"]
                    if (timings["cache_n"] or timings["prompt_n"] != len(ids)
                            or len(result["tokens"]) != output_tokens or timings["predicted_n"] != output_tokens):
                        raise RuntimeError("llama.cpp benchmark did not process the full fixed token workload")
                    if trial < warmup_rounds:
                        continue
                    measurements.append({
                        "input_ids": ids, "output_ids": result["tokens"], "wall_ns": perf_counter_ns() - start,
                        "timings": timings,
                    })
        finally:
            process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    version = subprocess.run([str(args.llama_server.resolve()), "--version"], capture_output=True, text=True,
                             check=True)
    return {"version": version.stdout + version.stderr, "command": command, "ready_ns": ready_ns,
            "rows": measurements, "memory": memory}


def get_reference(args: argparse.Namespace) -> dict[str, object]:
    device = torch.device("cuda", 0)
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("benchmark requires a visible ROCm GPU")
    with sample_memory(args.vram_file) as memory, open_qwen4_gguf(args.model) as checkpoint:
        start = perf_counter_ns()
        model = load_reference(checkpoint, args.config, device, args.expert_cache_mib)
        torch.cuda.synchronize(device)
        ready_ns = perf_counter_ns() - start
        measurements = []
        for ids in PROMPTS:
            for _ in range(args.rounds):
                bytes_before = model.weights.packed_bytes_read
                hits_before, misses_before = model.experts.hits, model.experts.misses
                result = generate(model, list(ids), OUTPUT, ignore_eos=True)
                result.update(packed_weight_bytes_read=model.weights.packed_bytes_read - bytes_before,
                              expert_hits=model.experts.hits - hits_before,
                              expert_misses=model.experts.misses - misses_before)
                measurements.append(result)
                print(f"reference prompt={len(ids)} output={result['output_ids']}", flush=True)
    return {"torch": torch.__version__, "transformers": transformers.__version__, "ready_ns": ready_ns,
            "expert_cache_mib": args.expert_cache_mib, "rows": measurements, "memory": memory}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--llama-server", required=True, type=Path)
    parser.add_argument("--vram-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", default=2, type=int)
    parser.add_argument("--port", default=55481, type=int)
    parser.add_argument("--expert-cache-mib", default=1024, type=int)
    args = parser.parse_args()
    if args.rounds < 1 or args.expert_cache_mib < 0:
        parser.error("rounds must be positive and the expert cache budget must be nonnegative")
    llama = get_llama(args)
    args.output.write_text(json.dumps({"llama": llama}, indent=2) + "\n")
    reference = get_reference(args)
    exact = [a["output_ids"] == b["output_ids"] for a, b in zip(llama["rows"], reference["rows"], strict=True)]
    args.output.write_text(json.dumps({"llama": llama, "reference": reference, "exact_token_parity": exact},
                                      indent=2) + "\n")


if __name__ == "__main__":
    main()
