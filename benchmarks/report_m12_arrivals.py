"""Validate fixed arrivals, replay FIFO and align dispatch windows with APU samples."""

import argparse
from bisect import bisect_right
from collections import Counter, OrderedDict, defaultdict
from hashlib import sha256
from itertools import pairwise
import json
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any

from m12_arrivals import plan, recipe, references
from report_m12_meter import Meter, calibration
from report_m12_multi import overlap, rotation
from report_m12_policy import check_drain
from run_m12 import distribution


def verify(row: dict[str, Any], slots: int, refs: dict[str, Any]) -> None:
    check_drain(row, 0)
    arrivals = plan(slots, row["scenario"])
    stamps = row["tokens_ns"]
    if (row["arrivals"] != {k: list(v) for k, v in arrivals.items()}
            or list(row["submitted_ns"]) != list(arrivals) or set(stamps) != arrivals.keys()
            or row["jobs"] != {k: k for k in arrivals} or row["mixed"] != ("long" in arrivals)):
        raise ValueError("changed workload or arrival order")
    for k, (ms, _) in arrivals.items():
        ids = refs[k]["output_ids"]
        if (len(stamps[k]) != len(ids) or len(ids) != recipe(k)[1] or row["limits"][k] != len(ids)
                or sha256(json.dumps(ids).encode()).hexdigest() != row["output_sha256"][k]):
            raise ValueError(f"incomplete or changed output for {k}")
        if not ms*10**6 <= row["submitted_ns"][k] <= row["first_dispatch_ns"][k] < stamps[k][0]:
            raise ValueError("invalid arrival or dispatch")
    dispatches = row["dispatches"]
    widths = Counter(len(keys) for _, keys in row["batches"])
    joint = sum(k*v for k, v in widths.items())
    adaptive = row.get("arm") in ("adaptive", "boundary")
    allowed = range(2, slots+1) if adaptive else (slots-1, slots)
    if (not widths.keys() <= set(allowed) or bool(widths) != row["wide"]
            or joint != row["joint_rows"] or (row["audit"] and row["observed_rows"] != joint)
            or row["widths"] != {str(w): widths[w] for w in allowed}):
        raise ValueError("joint execution does not match policy")
    if (not dispatches or any(a >= b for a, b, _ in dispatches)
            or any(a[1] > b[0] for a, b in pairwise(dispatches))
            or dispatches[-1][1] != row["elapsed_ns"]
            or row["elapsed_ns"] != max(ts[-1] for ts in stamps.values())
            or [(a, b) for a, b, w in dispatches if not w] != [(a, b) for *_, a, b in row["prefill"]]
            or Counter(t for ts in stamps.values() for t in ts[1:]) != {b: w for _, b, w in dispatches if w}
            or {b: w for _, b, w in dispatches if w > 1} != {t: len(keys) for t, keys in row["batches"]}):
        raise ValueError("inconsistent dispatch trace")
    for k, ts in stamps.items():
        steps = [turn for turn in row["prefill"] if turn[0] == k]
        if not steps or steps[0][-2] != row["first_dispatch_ns"][k] or steps[-1][-1] != ts[0]:
            raise ValueError("inconsistent Prefill boundaries")
    rotation(stamps, slots, row["batches"])


def gap_breakdown(row: dict[str, Any]) -> dict[str, Any]:
    """Attribute actual order statistics to wall time inside each dispatch type."""
    gaps = sorted((b-a, a, b, k) for k, ts in row["tokens_ns"].items() for a, b in pairwise(ts))
    result = {}
    for name, index in (("p99", ceil(len(gaps)*0.99)-1), ("max", -1)):
        elapsed, left, right, key = gaps[index]
        steps = [[width, (b-a)/1e6] for a, b, width in row["dispatches"] if left <= a and b <= right]
        result[name] = dict(request=key, interval_ms=elapsed/1e6, steps=steps,
                            other_ms=elapsed/1e6-sum(ms for _, ms in steps))
    return result


def replay_groups(rows: list[dict[str, Any]], slots: int, capacity: int, *, stable: bool) -> dict[str, int]:
    """Replay the same dispatches with a physical-slot permutation after each drain.

    This estimates misses only. Each recorded workload fills all slots before
    its first completion and never drains again until the end of the trial.
    """
    groups: OrderedDict[tuple[int, ...], None] = OrderedDict()
    order = list(range(slots))
    hits = misses = evicted = warm_misses = 0
    for row in rows:
        assigned = row["slots"]
        arrivals = list(row["arrivals"])
        if ([assigned[k] for k in arrivals[:slots]] != list(range(slots))
                or max(row["submitted_ns"][k] for k in arrivals[:slots])
                >= min(ts[-1] for ts in row["tokens_ns"].values())):
            raise ValueError("expected a full initial cohort")
        before = misses
        for _, keys in row["batches"]:
            group = tuple(sorted(order[assigned[k]] for k in keys))
            if len(set(group)) != len(keys):
                raise ValueError("aliased physical slot")
            if group in groups:
                hits += 1
                groups.move_to_end(group)
            else:
                misses += 1
                if len(groups) == capacity:
                    groups.popitem(last=False)
                    evicted += 1
                groups[group] = None
        if not row["audit"]:
            warm_misses += misses-before
        if stable:
            if (row["captures"] != misses-before or row["stats"]["joint_groups"] != len(groups)
                    or row["stats"]["joint_evictions"] != evicted):
                raise ValueError("physical Graph accounting mismatch")
        else:
            # A replacement in the same slot supersedes the earlier release.
            ties = {t: members for t, members in row["batches"]}
            released = {}
            for key, ts in row["tokens_ns"].items():
                last = ts[-1]
                when = (last, ties.get(last, [key]).index(key))
                slot = order[assigned[key]]
                released[slot] = max(when, released.get(slot, (0, 0)))
            order = sorted(released, key=released.__getitem__, reverse=True)
    return dict(hits=hits, misses=misses, timed_misses=warm_misses, evictions=evicted, retained=len(groups))


def metrics(row: dict[str, Any], meter: Meter) -> dict[str, Any]:
    stamps = row["tokens_ns"]
    arrivals = {k: ms*10**6 for k, (ms, _) in row["arrivals"].items()}
    start, end = row["start_ns"], row["elapsed_ns"]
    count = sum(map(len, stamps.values()))
    durations = Counter()
    scalar = Counter()
    slots = max(map(int, row["widths"]))
    for a, b, w in row["dispatches"]:
        durations["prefill" if not w else "scalar" if w == 1 else "joint"] += b-a
        if w == 1:
            ready = [k for k, ts in stamps.items() if ts[0] <= a < ts[-1]]
            if len(ready) < min(map(int, row["widths"])):
                scalar["below_width"] += 1
            elif "chat" in ready:
                scalar["with_short_prompt"] += 1
            else:
                scalar["other"] += 1
    result: dict[str, Any] = dict(seconds=end/1e9, tok_s=count*1e9/end, outputs=count,
                                  captures=row["captures"], joint_rows=row["joint_rows"],
                                  joint_pct=100*row["joint_rows"]/(count-len(stamps)),
                                  peak_gib=row["drained"]["peak_allocated"]/2**30,
                                  other_s=(end-sum(durations.values()))/1e9)
    for field in ("prefill", "scalar", "joint"):
        result[field+"_s"] = durations[field]/1e9
    for reason in ("below_width", "with_short_prompt", "other"):
        result["scalar_"+reason] = scalar[reason]
    result["decode_s"] = result["scalar_s"]+result["joint_s"]
    result["dispatch_decode_tok_s"] = (count-len(stamps))/result["decode_s"]
    if scalar:
        result["scalar_ms_per_row"] = 1e3*result["scalar_s"]/sum(scalar.values())
    if row["joint_rows"]:
        result["joint_ms_per_row"] = 1e3*result["joint_s"]/row["joint_rows"]
    result.update(meter.window(start, start+end))
    result["gb_per_output"] = result["total_gbs"]/result["tok_s"]
    if "arm" in row:
        turns = [step[-1] for step in row["prefill"]]
        counts = [bisect_right(turns, y)-bisect_right(turns, x) for ts in stamps.values()
                  for x, y in pairwise(ts)]
        result.update(multiple_turns=sum(c > 1 for c in counts), max_turns=max(counts),
                      peak_reserved_gib=row["drained"]["peak_reserved"]/2**30,
                      groups=row["stats"]["joint_groups"], evictions=row["stats"]["joint_evictions"])
    # A contiguous endpoint with no remaining Prefill. Skip three filter time constants.
    tail = row["prefill"][-1][-1]+3_000_000_000
    if end-tail > 1_000_000_000:
        result.update({"tail_"+k: v for k, v in meter.window(start+tail, start+end).items()})
        result["tail_s"] = (end-tail)/1e9
        result["tail_tok_s"] = sum(t > tail for ts in stamps.values() for t in ts)/result["tail_s"]
    delays = {
        "submission": [row["submitted_ns"][k]-v for k, v in arrivals.items()],
        "queue": [row["first_dispatch_ns"][k]-v for k, v in arrivals.items()],
        "ttft": [stamps[k][0]-v for k, v in arrivals.items()],
        "completion": [stamps[k][-1]-v for k, v in arrivals.items()],
        "tpot": [(ts[-1]-ts[0])/(len(ts)-1) for ts in stamps.values()],
        "itl": [b-a for ts in stamps.values() for a, b in pairwise(ts)],
    }
    if "long" in arrivals:
        short = {k: v for k, v in stamps.items() if k != "long"}
        a, b = arrivals["long"], stamps["long"][0]
        result.update(long_ttft_s=(b-a)/1e9, last_short_s=max(ts[-1] for ts in short.values())/1e9,
                      ready=sum(ts[0] <= a < ts[-1] for ts in short.values()))
        left = max(a, max(ts[0] for ts in short.values()))
        right = min(b, min(ts[-1] for ts in short.values()))
        if left < right:
            result["jain"] = overlap(short, left, right)["jain"]
        gaps = sorted((y-x, x, y) for ts in short.values() for x, y in pairwise(ts) if x < b and y > a)
        delays["short"] = [gap for gap, _, _ in gaps]
        if gaps:
            _, x, y = gaps[ceil(0.99*len(gaps))-1]
            turns = [(t, u) for *_, t, u in row["prefill"] if x <= t and u <= y]
            result["short_p99_prefill_turns"] = len(turns)
            result["short_p99_prefill_ms"] = sum(u-t for t, u in turns)/1e6
        result.update({"competition_"+k: v for k, v in meter.window(start+a, start+b).items()})
    for name, values in delays.items():
        if values:
            result.update({name+"_"+k: v for k, v in distribution(values).items()})
    for tenant in sorted({v[1] for v in row["arrivals"].values()}):
        waits = [row["first_dispatch_ns"][k]-arrivals[k] for k, (_, t) in row["arrivals"].items() if t == tenant]
        result[f"tenant_{tenant}_max_wait_ms"] = max(waits)/1e6
    return result


def report(source: Path, controls: Path, extra: Path) -> dict[str, Any]:
    data = json.loads(source.read_bytes())
    paths = controls, extra
    if data["controls"] != [sha256(p.read_bytes()).hexdigest() for p in paths]:
        raise ValueError("control mismatch")
    refs = references(controls, extra, json.loads(controls.read_bytes())["environment"])
    n = data["slots"]
    meter = Meter(source.with_suffix(".csv"))
    expected = [(i, scenario, wide) for i in range(data["pairs"]+1) for scenario in data["scenarios"]
                for wide in ([False, True] if i%2 else [True, False])]
    rows = data["rows"]
    adaptive = data.get("experiment") == "adaptive"
    if adaptive:
        names = ["adaptive", "boundary", "wide"]
        arms = [names[(i+j)%3] for i in range(data["pairs"]+1) for _ in data["scenarios"] for j in range(3)]
        expected = [(i, scenario, True) for i in range(data["pairs"]+1) for scenario in data["scenarios"]
                    for _ in range(3)]
        if not data["stable_slots"] or [r["arm"] for r in rows] != arms:
            raise ValueError("unexpected adaptive trial order")
    if (not rows or data["pairs"] < 1 or data["layers"] != 4
            or [(r["trial"], r["scenario"], r["wide"]) for r in rows] != expected
            or any(r["audit"] != (r["trial"] == 0) for r in rows)
            or any(a["start_ns"]+a["elapsed_ns"] > b["start_ns"] for a, b in pairwise(rows))):
        raise ValueError("missing audit, unmatched pair or overlapping timing")
    trials: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gaps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    steps = 0
    for row in rows:
        verify(row, n, refs)
        steps += sum(row["limits"].values())-len(row["limits"])
        if row["stats"]["decode_steps"] != steps:
            raise ValueError("Decode step count mismatch")
        if not row["audit"]:
            key = row["scenario"]+"/"+(row["arm"] if adaptive else "wide" if row["wide"] else "round")
            trials[key].append(metrics(row, meter))
            gaps[key].append(gap_breakdown(row))
    medians = {key: {k: median(r[k] for r in series) for k in series[0] if all(k in r for r in series)}
               for key, series in trials.items()}
    detail = {}
    if adaptive:
        detail["groups"] = dict(stable=replay_groups(rows, n, 24, stable=True),
                                simulated_lifo=replay_groups(rows, n, 24, stable=False))
    return dict(slots=n, meter=meter.summary(), medians=medians, trials=trials, gaps=gaps, **detail,
                audited=sum(len(r["jobs"]) for r in rows if r["audit"]),
                timed=sum(len(r["jobs"]) for r in rows if not r["audit"]),
                timed_outputs=sum(sum(r["limits"].values()) for r in rows if not r["audit"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--arrival-dir", type=Path, help="original controls and APU calibration directory")
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.traces:
        base = args.arrival_dir or path.parent
        calibration(base/"calibration.json")
        result = report(path, args.controls, base/"extra.json")
        path.with_suffix(".report.json").write_text(json.dumps(result, indent=2)+"\n")
        print(path, result["meter"], result["timed_outputs"])


if __name__ == "__main__":
    main()
