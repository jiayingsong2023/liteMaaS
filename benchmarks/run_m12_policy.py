"""Compare M12 slice and joint Decode policies, then exercise fault recovery."""

from hashlib import sha256
import json
from random import Random
from typing import Any

from m12_controls import arguments, metadata
from m12_faults import interrupt
from m9_baseline import load_model
from run_m12_multi import run
from mini_pd_engine.qwen4_runtime import Qwen4Runtime


def schedule(experiment: str, trial: int) -> list[tuple[bool, str]]:
    if experiment == "endurance":
        # Rotate three mixed arms so each occupies each position once.
        names = ["single", "round", "wide"]
        i = trial % 3
        burst = ["round", "wide"] if trial % 2 else ["wide", "round"]
        return [(True, k) for k in names[i:]+names[:i]] + [(False, k) for k in burst]
    names = ["single", "round"] if experiment == "round" else ["round", "wide"]
    return [(experiment != "refill", k) for k in (names if trial%2 else reversed(names))]


def main() -> None:
    args = arguments(__doc__, concurrent=True, policy=True)
    raw = args.controls.read_bytes()
    controls = json.loads(raw)
    if controls["environment"] != metadata(args):
        raise RuntimeError("controls mismatch")
    records: list[dict[str, Any]] = []
    faults: list[dict[str, Any]] = []
    data = dict(slots=args.slots, layers=args.layers, control_sha256=sha256(raw).hexdigest(),
                experiment=args.experiment, rows=records, faults=faults, seed=args.seed)
    args.output.parent.mkdir(exist_ok=True, parents=True)

    def save() -> None:
        tmp = args.output.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, separators=(",", ":"))+"\n")
        tmp.replace(args.output)

    active_ns = 0
    with load_model(args) as model:
        engine = Qwen4Runtime(model, context_tokens=32768, max_active=args.slots,
                              token_budget=32768+(args.slots-1)*4096, prefill_slice_layers=args.layers,
                              max_waiting=args.slots)
        for trial in range(args.pairs+1):
            for mixed, policy in schedule(args.experiment, trial):
                engine.slice_round = policy != "single"
                engine.wide_decode = policy == "wide"
                print("start", args.slots, trial, mixed, policy, flush=True)
                row = run(engine, controls["controls"], mixed=mixed, waves=2, audit=trial == 0)
                row.update(trial=trial, policy=policy)
                records.append(row)
                if trial:
                    active_ns += row["elapsed_ns"]
                print("done", row["elapsed_ns"]/1e9, row["yields"], row["widths"], row["captures"], flush=True)
                save()
        if args.experiment == "endurance":
            rng = Random(args.seed)
            modes: list[str] = []
            while active_ns < args.seconds*10**9 or len(faults) < 3:
                if not modes:
                    modes = ["error", "cancel", "timeout"]
                    rng.shuffle(modes)
                row = interrupt(engine, controls["controls"], modes.pop(), rng)
                active_ns += row["elapsed_ns"]
                faults.append(row)
                print("recovered", row["mode"], len(faults), active_ns/1e9, row["drained"], flush=True)
                save()
        data["active_ns"] = active_ns
        save()


if __name__ == "__main__":
    main()
