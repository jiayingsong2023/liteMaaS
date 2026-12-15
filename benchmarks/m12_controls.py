"""Independent nonpaged, one-request controls for the M12 concurrency traces."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import torch
import transformers

from m9_baseline import CHUNK, SETTINGS, load_model, make_prompt
from run_m11 import trial
from mini_pd_engine.qwen4_runtime import Qwen4Runtime


CASES = {f"s{i}": (2113, 201+i) for i in range(8)} | {"long": (32253, 113)}
LIMIT = 128


def arguments(description: str, *, concurrent: bool = False, policy: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    for key in ("model", "config", "output"):
        parser.add_argument("--"+key, required=True, type=Path)
    if concurrent:
        parser.add_argument("--controls", type=Path, required=True)
        parser.add_argument("--slots", required=True, type=int, choices=(4, 8))
        parser.add_argument("--waves", type=int, default=4)
        parser.add_argument("--layers", type=int, default=4, choices=(0, 4))
    if policy:
        parser.add_argument("--experiment", choices=("round", "joint", "refill", "endurance"), required=True)
        parser.add_argument("--pairs", type=int, default=3)
        parser.add_argument("--seconds", type=int, default=3600)
        parser.add_argument("--seed", type=int, default=1215)
    parser.set_defaults(context_tokens=32768)
    args = parser.parse_args()
    if policy and args.pairs < 1:
        parser.error("expected at least one pair")
    if concurrent and args.waves < 2:
        parser.error("continuous admission requires at least two waves")
    return args


def metadata(args: argparse.Namespace) -> dict[str, Any]:
    return dict(model=args.model.name, config_sha256=sha256(args.config.read_bytes()).hexdigest(),
                torch=str(torch.__version__), hip=torch.version.hip, device=torch.cuda.get_device_name(),
                transformers=transformers.__version__, settings=SETTINGS, context=args.context_tokens,
                chunk=CHUNK, output_tokens=LIMIT,
                prompts={k: [n, seed, sha256(json.dumps(make_prompt(n, seed)).encode()).hexdigest()]
                         for k, (n, seed) in CASES.items()})


def main() -> None:
    args = arguments(__doc__)
    controls: dict[str, Any] = {}
    with load_model(args) as model:
        runtime = Qwen4Runtime(model, context_tokens=args.context_tokens, max_active=1, paged=False)
        for key, recipe in CASES.items():
            print("control", key, flush=True)
            _, result = trial(runtime, {key: make_prompt(*recipe)}, LIMIT, batch=False, audit=True)
            controls.update(result)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(environment=metadata(args), controls=controls), indent=2)+"\n")


if __name__ == "__main__":
    main()
