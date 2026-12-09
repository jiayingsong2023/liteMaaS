"""Send a fixed-rate mix to the HTTP Gateway and verify it drains."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from time import perf_counter_ns, sleep

from run_baseline import Case, Gateway, IDLE_KEYS, exact_prompt, load_tokenizer, summarize, vram_samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--endpoint", default="http://127.0.0.1:38890")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vram-file", type=Path)
    parser.add_argument("--requests", type=int, default=1000)
    parser.add_argument("--rate", type=float, default=5.0, help="Requests per second")
    parser.add_argument("--seed", type=int, default=261209)
    args = parser.parse_args()
    if args.requests < 1 or not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("request count and rate must be positive and finite")

    backend = Gateway(args.endpoint)
    tokenizer = load_tokenizer(args.model_dir)
    cases = (Case(128, 4), Case(128, 8), Case(512, 4), Case(512, 8))
    prompts = {length: exact_prompt(tokenizer, length) for length in (128, 512)}
    workload = random.Random(args.seed).choices(cases, k=args.requests)
    warmup = [backend.request(case, prompts) for case in cases]
    if any(row.error or not row.finish for row in warmup):
        raise RuntimeError(f"warmup failed: {warmup}")

    before = backend.stats()
    if any(before[key] for key in IDLE_KEYS):
        raise RuntimeError(f"executor already busy: {before}")
    started_at = datetime.now(timezone.utc).isoformat()
    with vram_samples(args.vram_file) as samples, ThreadPoolExecutor(max_workers=32) as pool:
        origin = perf_counter_ns()
        deadlines = [origin + round(index * 1e9 / args.rate) for index in range(len(workload))]
        pending = []
        for case, deadline in zip(workload, deadlines, strict=True):
            remaining = deadline - perf_counter_ns()
            if remaining > 0:
                sleep(remaining / 1e9)
            pending.append(pool.submit(backend.request, case, prompts))
        rows = [future.result() for future in pending]
    after = backend.stats()
    counters = {
        key: after[key] - before[key] for key in
        ("prefill_steps", "prefill_chunks", "decode_steps", "handoffs", "network_kv_bytes")
    }
    window_ns = max(row.completed_ns for row in rows) - origin
    summary = summarize(rows, counters, window_ns)
    passed = (
        summary["errors"] == 0 and summary["generated_tokens"] is not None
        and not any(after[key] for key in IDLE_KEYS) and counters["network_kv_bytes"] == 0
        and all(delta >= 0 for delta in counters.values())
    )
    report = {
        "schema": 1, "backend": "gateway", "load": "open_loop", "started_at": started_at,
        "seed": args.seed, "requests_per_second": args.rate, "origin_ns": origin,
        "prompts": {length: {"text": text, "input_ids": ids} for length, (text, ids) in prompts.items()},
        "warmup": [asdict(row) for row in warmup], "counters_before": before, "counters_after": after,
        "counter_deltas": counters, "vram_samples": samples, "summary": summary, "passed": passed,
        "requests": [
            {"planned_dispatch_ns": deadline, **asdict(row)}
            for deadline, row in zip(deadlines, rows, strict=True)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n")
    temporary.replace(args.output)
    print(json.dumps({"passed": passed, **summary}, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
