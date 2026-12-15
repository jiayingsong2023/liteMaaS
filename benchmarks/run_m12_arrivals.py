"""Replay fixed wall-clock arrivals under one scheduling change, with external telemetry."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from m9_baseline import load_model
from m12_arrivals import plan, recipe, references
from m12_controls import metadata
from run_m12_multi import execute
from mini_pd_engine.qwen4_runtime import Qwen4Runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "config", "output", "controls", "extra"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--slots", type=int, choices=(4, 8), required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--scenario", choices=("burst", "late", "both"), default="both")
    parser.add_argument("--adaptive", action="store_true", help="compare Wide, Adaptive and Boundary on stable slots")
    parser.set_defaults(context_tokens=32768)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("at least one timed pair required")
    n = args.slots
    refs = references(args.controls, args.extra, metadata(args))
    scenarios = ["burst", "late"] if args.scenario == "both" else [args.scenario]
    rows: list[dict[str, Any]] = []
    data = dict(slots=n, layers=4, pairs=args.pairs, scenarios=scenarios, rows=rows,
                controls=[sha256(p.read_bytes()).hexdigest() for p in (args.controls, args.extra)])
    if args.adaptive:
        data.update(experiment="adaptive", stable_slots=True)
    with load_model(args) as model:
        runtime = Qwen4Runtime(model, context_tokens=32768, max_active=n, max_waiting=8,
                               token_budget=32768+(n-1)*4096, prefill_slice_layers=4, slice_round=True,
                               stable_slots=args.adaptive)
        for trial in range(args.pairs+1):
            for scenario in scenarios:
                arrivals = plan(n, scenario)
                jobs = {k: k for k in arrivals}
                inputs = {k: recipe(k)[0] for k in jobs}
                limits = {k: recipe(k)[1] for k in jobs}
                arms = ["round", "wide"] if trial%2 else ["wide", "round"]
                if args.adaptive:
                    names = ["adaptive", "boundary", "wide"]
                    offset = trial % len(names)
                    arms = names[offset:] + names[:offset]
                for arm in arms:
                    print("start", n, trial, scenario, arm, flush=True)
                    runtime.wide_decode = arm != "round"
                    runtime.adaptive_decode = arm in ("adaptive", "boundary")
                    runtime.chunk_round = arm == "boundary"
                    row = execute(runtime, refs, jobs, inputs, limits, mixed=scenario == "late",
                                  audit=trial == 0, arrivals=arrivals)
                    row.update(trial=trial, scenario=scenario, wide=runtime.wide_decode)
                    if args.adaptive:
                        row.update(arm=arm)
                    rows.append(row)
                    tmp = args.output.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, separators=(",", ":"))+"\n")
                    tmp.replace(args.output)
                    print("done", row["elapsed_ns"]/1e9, row["widths"], row["captures"], flush=True)


if __name__ == "__main__":
    main()
