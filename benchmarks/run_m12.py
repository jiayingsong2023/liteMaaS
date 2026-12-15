"""M12 mixed 4K + 32K. Change only the contended Prefill layer budget."""

import argparse
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from typing import Any

import torch

from m9_baseline import CHUNK, load_model, make_prompt
from run_m9 import expected
from run_m11 import trial
from mini_pd_engine.qwen4_runtime import Qwen4Runtime


def distribution(ns: list[int]) -> dict[str, float]:
    ordered = sorted(ns)
    return {f"p{p}_ms": ordered[ceil(len(ns)*p/100)-1]/1e6 for p in (50, 95, 99, 100)}


def summarize(trace: dict[str, Any]) -> dict[str, Any]:
    stamps = trace["tokens_ns"]
    a, b = stamps["a"], stamps["b"]
    waits = [end-start for key, _, _, _, start, end in trace["prefill"]
             if key == "b" and a[0] <= start < b[0]]
    gaps = [end-start for start, end in zip(a, a[1:]) if start < b[0]]
    return dict(
        contended_prefill_turns=len(waits), turn=distribution(waits),
        a_decodes_before_b=sum(t < b[0] for t in a[1:]),
        a_gap_during_prefill=distribution(gaps),
        itl={k: distribution([y-x for x, y in zip(ts, ts[1:])]) for k, ts in stamps.items()},
        tpot_ms={k: (ts[-1]-ts[0])/1e6/(len(ts)-1) for k, ts in stamps.items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "config", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--baselines", type=Path, default=Path(__file__).parent / "results/2026-12-14/m9")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--layers", type=int, default=4)
    parser.set_defaults(context_tokens=32768)
    args = parser.parse_args()
    # With one layer the short stream finishes before the first paired step.
    if args.pairs < 1 or not 2 <= args.layers < 40:
        parser.error("need positive pairs and 2 to 39 layers to exercise joint Decode")
    cases = {"a": (3583, 113), "b": (32253, 113)}
    prompts = {name: make_prompt(*recipe) for name, recipe in cases.items()}
    ref = {"a": expected(args, 4096), "b": expected(args, 32768)}
    rows: list[dict[str, Any]] = []
    data = dict(model=args.model.name, config_sha256=sha256(args.config.read_bytes()).hexdigest(),
                context=args.context_tokens, prompts=cases, output_tokens=512, chunk=CHUNK,
                device=torch.cuda.get_device_name(), hip=torch.version.hip, torch=torch.__version__,
                control_sha256={k: sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()
                                for k, v in ref.items()}, rows=rows)
    with load_model(args) as model:
        burst = 2
        runtime = Qwen4Runtime(model, context_tokens=32768, token_budget=36864,
                               chunk_tokens=CHUNK, decode_burst=burst)
        # A finishes on its second turn. Only B's first chunk has run at that point.
        contended = ceil(len(prompts["b"])/CHUNK)-1
        depth = model.model.config.num_hidden_layers
        for n in range(args.pairs+1):
            for layers in ((0, args.layers) if n % 2 else (args.layers, 0)):
                runtime.prefill_slice_layers = layers
                trace: dict[str, Any] = {}
                torch.cuda.reset_peak_memory_stats()
                before = runtime.stats()
                row, _ = trial(runtime, prompts, 512, batch=True, audit=not n, references=ref,
                               trace=trace if n else None)
                row.update(trial=n, layers=layers, peak_allocated=torch.cuda.max_memory_allocated(),
                           yields=row["stats"]["prefill_yields"]-before["prefill_yields"])
                expected_yields = contended*(ceil(depth/layers)-1) if layers else 0
                expected_pairs = data["output_tokens"] - 1 - contended*burst - expected_yields
                if row["yields"] != expected_yields or row["paired_steps"] != expected_pairs:
                    raise RuntimeError("incorrect Prefill path")
                if n:
                    row.update(trace=trace, **summarize(trace))
                print(n, layers, row["yields"], row.get("requests"), row.get("a_gap_during_prefill"), flush=True)
                rows.append(row)
                args.output.parent.mkdir(exist_ok=True, parents=True)
                args.output.write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()
