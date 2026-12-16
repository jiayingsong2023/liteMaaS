"""M13.5 paired LiteCache trials on the M12 open-loop service traces."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from m9_baseline import Audit, check, load_model
from m12_arrivals import plan, recipe, references
from m12_controls import metadata
from run_m12_multi import execute, verify_drain
from run_m13 import PrefixAudit, compare, idle
from mini_pd_engine.qwen4_litecache import LiteCache
from mini_pd_engine.qwen4_runtime import Qwen4Runtime

MODES = ("off", "private", "shared", "slru")
CAPACITY = 2 << 30


def order(trial: int) -> list[str]:
    # Williams design. Each mode runs once in each position over four timed rounds.
    if not trial:
        return list(MODES)
    return [MODES[(trial-1+i) % 4] for i in (0, 1, 3, 2)]


class MixedAudit(PrefixAudit):
    @contextmanager
    def capture(self) -> Iterator[None]:
        with super().capture(), self.record():
            yield


class CacheProbe:
    """Preserve warmed Decode graphs, but never share prefixes between arms."""

    def __init__(self, runtime: Qwen4Runtime, mode: str, indices: dict[str, list[str]]) -> None:
        verify_drain(runtime)
        if mode not in MODES or runtime.stats().get("prefix_entries", 0):
            raise ValueError("unknown mode or nonempty cache")
        runtime.prefill.prefixes = None if mode == "off" else LiteCache(
            CAPACITY, "m13.5", pool=None if mode == "private" else runtime.memory,
            checkpoint_tokens=4096 if mode == "slru" else 2048,
            policy="slru" if mode == "slru" else "lru")
        self.mode = mode
        self.indices = indices
        self.checks: dict[str, MixedAudit] = {}
        self.restored: dict[str, int] = {}
        self.saved: dict[str, int] = {}
        self.digests: dict[str, str] = {}

    def checker(self, key: str) -> MixedAudit:
        self.checks[key] = MixedAudit()
        return self.checks[key]

    def observe(self, runtime: Qwen4Runtime, key: str) -> None:
        if key in self.restored:
            raise RuntimeError("repeated first dispatch")
        self.restored[key] = runtime._requests[key].restored_tokens
        self.saved[key] = runtime.stats()["saved_active_pages"]

    def finish(self, runtime: Qwen4Runtime) -> dict[str, Any]:
        retained = idle(runtime)
        runtime.clear_litecache()
        return dict(retained=retained, restored=self.restored, saved_pages=self.saved,
                    audit_sha256=self.digests)

    def validate(self, key: str, ids: list[int], ref: dict[str, Any]) -> None:
        checker = self.checks[key]
        # Anchor per-call hashes to the complete, independent nonpaged M12 digest.
        if self.mode == "off":
            check(Audit.report(checker, ids), ref)
            if len(checker.indices) != ref["prefill_qsa"]["calls"]:
                raise RuntimeError("incomplete QSA capture")
            self.indices[key] = checker.indices
        actual = checker.report(ids)
        compare(actual, dict(ref, prefill_qsa=self.indices[key]), self.restored[key])
        self.digests[key] = sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "config", "output", "controls", "extra"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--slots", type=int, choices=(4, 8), required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--scenario", choices=("burst", "late", "both"), default="both")
    parser.add_argument("--isolate-modes", action="store_true",
                        help="give each arm its own warmed runtime and default 24-group graph cache")
    parser.set_defaults(context_tokens=32768)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("at least one timed round required")
    n = args.slots
    env = metadata(args)
    refs = references(args.controls, args.extra, env)
    scenarios = ["burst", "late"] if args.scenario == "both" else [args.scenario]
    rows: list[dict[str, Any]] = []
    indices: dict[str, list[str]] = {}
    data = dict(slots=n, layers=4, rounds=args.rounds, scenarios=scenarios, rows=rows,
                environment=env, capacity=CAPACITY, qsa=indices,
                controls=[sha256(p.read_bytes()).hexdigest() for p in (args.controls, args.extra)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.isolate_modes:
        data.update(isolate_modes=True)
    with load_model(args) as model:
        runtimes: dict[str, Qwen4Runtime] = {}
        for trial in range(args.rounds+1):
            for scenario in scenarios:
                arrivals = plan(n, scenario)
                jobs = {k: k for k in arrivals}
                inputs = {k: recipe(k)[0] for k in jobs}
                limits = {k: recipe(k)[1] for k in jobs}
                for mode in order(trial):
                    print("start", n, trial, scenario, mode, flush=True)
                    owner = mode if args.isolate_modes else "common"
                    if owner not in runtimes:
                        runtimes[owner] = Qwen4Runtime(
                            model, context_tokens=32768, max_active=n, max_waiting=8,
                            token_budget=32768+(n-1)*4096, prefill_slice_layers=4, slice_round=True,
                            stable_slots=True, adaptive_decode=True, chunk_round=True)
                    runtime = runtimes[owner]
                    probe = CacheProbe(runtime, mode, indices)
                    row = execute(runtime, refs, jobs, inputs, limits, mixed=scenario == "late",
                                  audit=trial == 0, arrivals=arrivals, probe=probe)
                    row.update(trial=trial, scenario=scenario, wide=True, arm="boundary", mode=mode)
                    rows.append(row)
                    tmp = args.output.with_suffix(".tmp")
                    tmp.write_text(json.dumps(data, separators=(",", ":"))+"\n")
                    tmp.replace(args.output)
                    print("done", row["elapsed_ns"]/1e9, row["chunks"], probe.restored,
                          row["captures"], flush=True)


if __name__ == "__main__":
    main()
