"""Run a closed-loop M6 baseline and checkpoint raw request and memory observations."""

import argparse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from functools import partial
from itertools import pairwise, product
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
from threading import Event, Thread
from time import perf_counter_ns
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch
import transformers

from mini_pd_engine.executor import SharedExecutor
from mini_pd_engine.gateway import TextOutput
from mini_pd_engine.model import load_model
from mini_pd_engine.tokenizer import MODEL_ID, MODEL_REVISION, load_tokenizer


CONTEXT = 4096
SAMPLE_SECONDS = 0.05
IDLE_KEYS = ("active_requests", "active_caches", "reserved_kv_bytes")


@dataclass(frozen=True)
class Case:
    prompt_tokens: int
    max_output: int

    @property
    def key(self) -> str:
        return f"{self.prompt_tokens}+{self.max_output}"


@dataclass(frozen=True)
class Scenario:
    name: str
    concurrency: int
    cases: tuple[Case, ...]
    reject: bool = False
    capacity_probe: bool = False


@dataclass
class Observation:
    case: str
    dispatch_ns: int
    completed_ns: int = 0
    visible_ns: list[int] = field(default_factory=list)
    token_ns: list[int] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    text: str = ""
    finish: str | None = None
    error: str | None = None
    http_status: int | None = None
    done: bool | None = None


def scenarios(profile: str, seed: int) -> list[Scenario]:
    selected = [
        Scenario(f"{n}+{out}/c{c}", c, (Case(n, out),))
        for n, out, c in product((128, 512, 1024), (32, 128), (1, 2, 4))
    ]
    selected += [
        Scenario(f"3968+128/c{c}", c, (Case(3968, 128),)) for c in (1, 2)
    ]
    selected += [Scenario("mixed/c4", 4, (Case(128, 32), Case(3968, 128)))]
    if profile == "smoke":
        selected = [Scenario("128+8/c1", 1, (Case(128, 8),))]
    random.Random(seed).shuffle(selected)
    if profile == "full":
        selected.append(Scenario("capacity-3968+128/c4", 4, (Case(3968, 128),), capacity_probe=True))
    return selected + [
        Scenario(f"reject-{n}+128", 1, (Case(n, 128),), reject=True) for n in (3969, 4096)
    ]


def encode(tokenizer: transformers.PreTrainedTokenizerBase, prompt: str) -> list[int]:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, return_dict=False,
    )


def exact_prompt(tokenizer: transformers.PreTrainedTokenizerBase, size: int) -> tuple[str, list[int]]:
    def text(count: int) -> str:
        return "Ignore this filler:" + " x" * count + (
            "\nWrite consecutive positive integers starting at 1, separated by spaces. "
            "Keep counting until you are cut off. Output only the numbers."
        )

    count = size - len(encode(tokenizer, text(0)))
    for _ in range(8):
        if count < 0:
            break
        prompt = text(count)
        ids = encode(tokenizer, prompt)
        if len(ids) == size:
            return prompt, ids
        count += size - len(ids)
    raise ValueError(f"could not build a prompt of exactly {size} templated tokens")


def parse_sse(lines: Iterable[bytes], observation: Observation, clock=perf_counter_ns) -> None:
    for line in lines:
        if not line.startswith(b"data: "):
            continue
        received = clock()
        data = line[6:].strip()
        if data == b"[DONE]":
            observation.done = True
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError(f"SSE error: {event['error'].get('message', 'unknown')}")
        choice = event["choices"][0]
        delta = choice["delta"].get("content", "")
        if observation.finish is not None:
            raise ValueError("received another SSE event after the finish reason")
        if delta:
            observation.visible_ns.append(received)
            observation.text += delta
        if choice["finish_reason"] is not None:
            observation.finish = choice["finish_reason"]
    if not observation.done or observation.finish not in {"stop", "length"}:
        raise ValueError("SSE ended without a valid finish reason and [DONE]")


class Gateway:
    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint.rstrip("/")

    def stats(self) -> dict[str, int]:
        with urlopen(self.endpoint + "/metrics", timeout=10) as response:
            return {
                name.removeprefix("mini_pd_").removesuffix("_total"): int(value)
                for line in response.read().decode().splitlines() if line.startswith("mini_pd_")
                for name, value in [line.split()]
            }

    def request(self, case: Case, prompts: dict[int, tuple[str, list[int]]]) -> Observation:
        body = json.dumps({
            "model": MODEL_ID, "messages": [{"role": "user", "content": prompts[case.prompt_tokens][0]}],
            "max_tokens": case.max_output, "temperature": 0, "stream": True,
        }).encode()
        request = Request(self.endpoint + "/v1/chat/completions", body, {"Content-Type": "application/json"})
        result = Observation(case.key, perf_counter_ns(), done=False)
        try:
            with urlopen(request, timeout=60) as response:
                result.http_status = response.status
                if response.headers.get_content_type() != "text/event-stream":
                    raise ValueError("expected text/event-stream")
                parse_sse(response, result)
        except HTTPError as error:
            with error:
                result.http_status = error.code
                result.error = error.read(1024).decode(errors="replace")
        except (OSError, ValueError, KeyError, IndexError) as error:
            result.error = str(error)
        result.completed_ns = perf_counter_ns()
        return result

    def run(self, workload: list[Case], concurrency: int,
            prompts: dict[int, tuple[str, list[int]]]) -> list[Observation]:
        with ThreadPoolExecutor(concurrency) as pool:
            return list(pool.map(partial(self.request, prompts=prompts), workload))


class Local:
    def __init__(self, model_dir: str | None, device: str, budget: int, *,
                 prefill_chunk_tokens: int | None, token_budget: int | None, kv_block_size: int | None,
                 paged_decode: bool) -> None:
        start = perf_counter_ns()
        self.model, self.tokenizer = load_model(model_dir, device)
        self.executor = SharedExecutor(
            self.model, cache_budget_bytes=budget,
            prefill_chunk_tokens=prefill_chunk_tokens, token_budget=token_budget,
            kv_block_size=kv_block_size, paged_decode=paged_decode,
        )
        self.load_ns = perf_counter_ns() - start

    def stats(self) -> dict[str, int]:
        return asdict(self.executor.stats())

    def run(self, workload: list[Case], concurrency: int,
            prompts: dict[int, tuple[str, list[int]]]) -> list[Observation]:
        requests = iter(workload)
        active: dict[str, tuple[Observation, TextOutput]] = {}
        observations: list[Observation] = []

        def submit() -> None:
            for case in requests:
                item = Observation(case.key, perf_counter_ns())
                observations.append(item)
                try:
                    text, expected = prompts[case.prompt_tokens]
                    ids = encode(self.tokenizer, text)
                    if ids != expected:
                        raise RuntimeError("workload token IDs changed")
                    key = self.executor.submit(
                        torch.tensor([ids], dtype=torch.long, device=self.model.device),
                        max_new_tokens=case.max_output, eos_token_ids=self.model.generation_config.eos_token_id,
                    )
                except (ValueError, RuntimeError) as error:
                    item.error = str(error)
                    item.completed_ns = perf_counter_ns()
                else:
                    active[key] = item, TextOutput(self.tokenizer)
                    return

        for _ in range(concurrency):
            submit()
        while active:
            event = self.executor.step()
            if event is None:
                raise RuntimeError("executor stalled with active requests")
            sampled = perf_counter_ns()
            item, text = active[event.request_id]
            item.token_ids.append(event.token_id)
            item.token_ns.append(sampled)
            if text.add(event):
                item.visible_ns.append(perf_counter_ns())
            if event.finish_reason:
                item.finish = event.finish_reason
                item.text = text.text
                item.completed_ns = perf_counter_ns()
                del active[event.request_id]
                submit()
        return observations


@contextmanager
def vram_samples(path: Path | None):
    samples: list[tuple[int, int]] = []
    if path is None:
        yield samples
        return

    def read() -> None:
        samples.append((perf_counter_ns(), int(path.read_text())))

    read()
    stop = Event()

    def sample() -> None:
        while not stop.wait(SAMPLE_SECONDS):
            read()

    thread = Thread(target=sample)
    thread.start()
    try:
        yield samples
    finally:
        stop.set()
        thread.join()
        read()


def percentiles(values_ns: list[int | float]) -> dict[str, int | float | None]:
    ordered = sorted(values_ns)
    result: dict[str, int | float | None] = {"n": len(ordered)}
    for percentile in (50, 95, 99):
        if ordered:
            position = (len(ordered) - 1) * percentile / 100
            lower = int(position)
            upper = min(lower + 1, len(ordered) - 1)
            value = ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])
            result[f"p{percentile}_ms"] = round(value / 1e6, 3)
        else:
            result[f"p{percentile}_ms"] = None
    return result


def summarize(rows: list[Observation], counters: dict[str, int], window_ns: int) -> dict:
    successes = [r for r in rows if not r.error and r.finish]
    periods = [r.token_ns for r in successes if r.token_ns]
    generated = None
    if len(successes) == len(rows) and counters["prefill_steps"] == len(rows):
        generated = counters["prefill_steps"] + counters["decode_steps"]
        if any(r.token_ids for r in rows) and sum(len(r.token_ids) for r in rows) != generated:
            raise RuntimeError("raw token counts do not match the executor counters")

    return {
        "requests": len(rows), "successes": len(successes), "errors": len(rows) - len(successes),
        "finish_reasons": {reason: sum(r.finish == reason for r in successes) for reason in ("stop", "length")},
        "zero_visible": sum(not r.visible_ns for r in successes),
        "wall_ms": round(window_ns / 1e6, 3),
        "requests_per_s": round(len(successes) * 1e9 / window_ns, 3),
        "generated_tokens": generated,
        "generated_tokens_per_s": round(generated * 1e9 / window_ns, 3) if generated is not None else None,
        "ttft": percentiles([r.visible_ns[0] - r.dispatch_ns for r in successes if r.visible_ns]),
        "completion": percentiles([r.completed_ns - r.dispatch_ns for r in successes]),
        "visible_chunk_itl": percentiles([b - a for r in successes for a, b in pairwise(r.visible_ns)]),
        "token_itl": percentiles([b - a for points in periods for a, b in pairwise(points)]),
        "t1_to_t2": percentiles([points[1] - points[0] for points in periods if len(points) > 1]),
        "tpot": percentiles([(points[-1] - points[0]) / (len(points) - 1)
                             for points in periods if len(points) > 1]),
    }


def run_trial(backend: Local | Gateway, scenario: Scenario, rounds: int, slots: int,
              prompts: dict[int, tuple[str, list[int]]], vram: Path | None) -> dict:
    workload = [scenario.cases[i % len(scenario.cases)] for i in range(scenario.concurrency * slots)]
    traces = []
    counter_names = ("prefill_steps", "decode_steps", "handoffs", "network_kv_bytes")
    combined = dict.fromkeys(counter_names, 0)
    all_rows: list[Observation] = []
    window_ns = 0
    for trial_index in range(rounds):
        before = backend.stats()
        if "prefill_chunks" in before:
            combined.setdefault("prefill_chunks", 0)
        if "paged_decode_steps" in before:
            combined.setdefault("paged_decode_steps", 0)
        if any(before[key] for key in IDLE_KEYS):
            raise RuntimeError(f"executor already busy: {before}")
        local_gpu = isinstance(backend, Local) and backend.model.device.type == "cuda"
        if local_gpu:
            torch.cuda.reset_peak_memory_stats(backend.model.device)
        with vram_samples(vram) as samples:
            rows = backend.run(workload, scenario.concurrency, prompts)
        after = backend.stats()
        if any(after[key] for key in IDLE_KEYS):
            raise RuntimeError(f"executor resources did not drain: {after}")
        delta = {key: after[key] - before[key] for key in combined}
        if any(value < 0 for value in delta.values()):
            raise RuntimeError("executor counters reset during a trial")
        for key, value in delta.items():
            combined[key] += value
        start = min(r.dispatch_ns for r in rows)
        elapsed = max(r.completed_ns for r in rows) - start
        window_ns += elapsed
        all_rows.extend(rows)
        traces.append({
            "round": trial_index + 1, "counters_before": before, "counters_after": after,
            "window_ns": elapsed, "origin_ns": start,
            "vram_samples": samples,
            "local_cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated() if local_gpu else None,
            "local_cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved() if local_gpu else None,
            "requests": [asdict(r) for r in rows],
        })
    peaks = [max(value for _, value in t["vram_samples"]) for t in traces if t["vram_samples"]]
    increases = [
        max(value for _, value in t["vram_samples"]) - t["vram_samples"][0][1]
        for t in traces if t["vram_samples"]
    ]
    result = {
        "name": scenario.name, "concurrency": scenario.concurrency, "expected_reject": scenario.reject, "capacity_probe": scenario.capacity_probe,
        "rounds": traces, "counter_deltas": combined,
        "sampled_vram_peak_bytes": max(peaks, default=None),
        "sampled_vram_peak_above_trial_start_bytes": max(increases, default=None),
    }
    if scenario.reject:
        result["passed"] = not any(combined.values()) and all(
            r.error and "context budget" in r.error and (r.http_status == 400 if isinstance(backend, Gateway) else True)
            for r in all_rows
        )
    elif scenario.capacity_probe:
        accepted = [r for r in all_rows if r.finish and not r.error]
        denied = [r for r in all_rows if r.error and "KV cache budget" in r.error]
        result["accepted"] = len(accepted)
        result["capacity_rejected"] = len(denied)
        result["passed"] = (
            bool(accepted) and bool(denied) and len(accepted) + len(denied) == len(all_rows)
            and combined["prefill_steps"] == len(accepted)
            and all(r.http_status == 429 for r in denied if isinstance(backend, Gateway))
        )
    else:
        summary = summarize(all_rows, combined, window_ns)
        result["summary"] = summary
        result["passed"] = (
            summary["errors"] == 0 and summary["generated_tokens"] is not None
            and combined["network_kv_bytes"] == 0
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("local", "gateway"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir")
    parser.add_argument("--endpoint", default="http://127.0.0.1:38890")
    parser.add_argument("--device", choices=("rocm", "cpu"), default="rocm")
    parser.add_argument("--profile", choices=("full", "smoke"), default="full")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--requests-per-slot", type=int, default=1)
    parser.add_argument("--seed", type=int, default=261209)
    parser.add_argument("--vram-file", type=Path)
    parser.add_argument("--metadata-json", type=Path)
    parser.add_argument("--source-commit", help="Git commit of the runner checkout when Git is unavailable")
    parser.add_argument("--prefill-chunk-tokens", type=int)
    parser.add_argument("--token-budget", type=int)
    parser.add_argument("--kv-block-size", type=int)
    parser.add_argument("--paged-decode", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.requests_per_slot) < 1:
        parser.error("rounds and requests per slot must be positive")
    if args.kv_block_size is not None and not 1 <= args.kv_block_size <= CONTEXT:
        parser.error("KV block size must be within the context limit")
    source_commit = args.source_commit
    if source_commit is None:
        source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    selected = scenarios(args.profile, args.seed)
    budget = 128 * 1024**2
    backend: Local | Gateway = (
        Local(args.model_dir, args.device, budget,
              prefill_chunk_tokens=args.prefill_chunk_tokens, token_budget=args.token_budget,
              kv_block_size=args.kv_block_size, paged_decode=args.paged_decode)
        if args.backend == "local" else Gateway(args.endpoint)
    )
    if isinstance(backend, Local):
        prefill_limit = backend.executor.prefill_chunk_limit
        decode_limit = backend.executor.decode_burst_limit
        block_size = backend.executor.kv_block_size
        paged_decode = backend.executor.paged_decode_enabled
    else:
        observed = backend.stats()
        prefill_limit = observed.get("prefill_chunk_limit") or None
        decode_limit = observed.get("decode_burst_limit") or None
        block_size = observed.get("kv_block_size")
        paged_decode = bool(observed.get("paged_decode_enabled"))
        if args.paged_decode and not paged_decode:
            parser.error("Gateway Executor did not enable paged Decode")
        if args.kv_block_size is not None and block_size != args.kv_block_size:
            parser.error(f"Gateway Executor reports KV block size {block_size}")
        if args.prefill_chunk_tokens is not None or args.token_budget is not None:
            expected_prefill_limit = min(
                limit for limit in (CONTEXT, args.prefill_chunk_tokens, args.token_budget) if limit is not None
            )
            expected_decode_limit = min(2, args.token_budget) if args.token_budget is not None else 2
            if (prefill_limit, decode_limit) != (expected_prefill_limit, expected_decode_limit):
                parser.error(f"Gateway Executor reports chunk/burst limits {prefill_limit}/{decode_limit}")
    tokenizer = backend.tokenizer if isinstance(backend, Local) else load_tokenizer(args.model_dir)
    lengths = {case.prompt_tokens for scenario in selected for case in scenario.cases} | {128, 1024}
    prompts = {length: exact_prompt(tokenizer, length) for length in sorted(lengths)}
    report = {
        "schema": 1, "backend": args.backend, "started_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "model": MODEL_ID, "revision": MODEL_REVISION, "python": platform.python_version(),
            "kernel": platform.release(), "torch_client": torch.__version__, "transformers": transformers.__version__,
            "hip_client": torch.version.hip, "source_commit": source_commit,
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "executor_model_load_ns": backend.load_ns if isinstance(backend, Local) else None,
            "device": str(backend.model.device) if isinstance(backend, Local) else "see deployment metadata",
            "dtype": str(backend.model.dtype) if isinstance(backend, Local) else "see deployment metadata",
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "deployment": json.loads(args.metadata_json.read_text()) if args.metadata_json else None,
        },
        "parameters": {
            "profile": args.profile, "load": "closed_loop", "seed": args.seed, "rounds": args.rounds,
            "requests_per_slot": args.requests_per_slot, "max_model_len": CONTEXT,
            "max_active_requests": 4, "decode_burst_limit": decode_limit,
            "prefill_chunk_limit": prefill_limit, "cache_budget_bytes": budget,
            "kv_block_size": block_size or None,
            "paged_decode": paged_decode,
            "vram_sample_interval_ms": SAMPLE_SECONDS * 1000, "vram_path": str(args.vram_file) if args.vram_file else None,
        },
        "prompts": {str(n): {"text": prompt, "input_ids": ids} for n, (prompt, ids) in prompts.items()},
        "warmup": [], "trials": [], "complete": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint() -> None:
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n")
        temporary.replace(args.output)

    checkpoint()
    for length in (128, 1024):
        rows = backend.run([Case(length, 8)], 1, prompts)
        if any(r.error or not r.finish for r in rows):
            raise RuntimeError(f"warmup failed: {rows}")
        report["warmup"].extend(asdict(row) for row in rows)
    for scenario in selected:
        result = run_trial(backend, scenario, 1 if scenario.reject else args.rounds,
                           1 if scenario.reject else args.requests_per_slot, prompts, args.vram_file)
        report["trials"].append(result)
        checkpoint()
        print(f"{args.backend} {scenario.name}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
    report["complete"] = True
    checkpoint()
    if not all(result["passed"] for result in report["trials"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
