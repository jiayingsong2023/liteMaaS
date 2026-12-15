"""Replay Decode order and calculate interval, fairness, and residency metrics offline."""

import argparse
from bisect import bisect_right
from collections import deque
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
from statistics import median
from typing import Any

from run_m12 import distribution


def rotation(stamps: dict[str, list[int]], slots: int, batches: list[list[Any]] | None = None) -> int:
    """Rebuild the ready queue from T1 through retirement, independently of dispatch."""
    ready: deque[str] = deque()
    since: dict[str, int] = {}
    steps = most = 0
    grouped = dict(batches or [])
    if len(grouped) != len(batches or []):
        raise ValueError("duplicate dispatch time")
    events: dict[int, dict[str, int]] = {}
    for k, ts in stamps.items():
        if any(x >= y for x, y in pairwise(ts)):
            raise ValueError("non-monotonic stream")
        for i, t in enumerate(ts):
            events.setdefault(t, {})[k] = i
    ordered = []
    for t, rows in sorted(events.items()):
        if t in grouped:
            keys = grouped.pop(t)
            if len(keys) < 2 or len(keys) != len(rows) or set(keys) != set(rows) or not all(rows.values()):
                raise ValueError("invalid joint dispatch")
        elif len(rows) == 1:
            keys = list(rows)
        else:
            raise ValueError("simultaneous scalar events")
        ordered.extend((k, rows[k]) for k in keys)
    if grouped:
        raise ValueError("unmatched joint dispatch")
    for key, i in ordered:
        if i:
            if not ready or ready.popleft() != key:
                raise ValueError(f"rotation violation at {key} token {i}")
            most = max(most, steps-since[key])
            steps += 1
        if i+1 < len(stamps[key]):
            ready.append(key)
            since[key] = steps
        if len(ready) > slots:
            raise ValueError("too many concurrent streams")
    if ready or most >= slots:
        raise ValueError("unfinished rotation or unbounded wait")
    return most


def overlap(stamps: dict[str, list[int]], start: int, stop: int) -> dict[str, Any]:
    if start >= stop or any(ts[0] > start or ts[-1] < stop for ts in stamps.values()):
        raise ValueError("no common Decode window")
    counts = {k: bisect_right(ts, stop)-bisect_right(ts, start) for k, ts in stamps.items()}
    if not min(counts.values()):
        raise ValueError("unserved stream in common window")
    return dict(start_ns=start, stop_ns=stop, counts=counts,
                jain=sum(counts.values())**2/(len(counts)*sum(x*x for x in counts.values())),
                tok_s=sum(counts.values())*1e9/(stop-start))


def describe(row: dict[str, Any], slots: int, *, staggered: bool = False) -> dict[str, Any]:
    stamps = row["tokens_ns"]
    submit = row["submitted_ns"]
    turns = [turn[-1] for turn in row["prefill"]]
    if turns != sorted(turns) or any(a >= b for *_, a, b in row["prefill"]):
        raise ValueError("invalid Prefill timestamps")
    peers = rotation(stamps, slots, row.get("batches"))
    requests = {}
    all_gaps = []
    blocked = []
    clean = []
    worst: dict[str, Any] = {"ms": 0.0}
    for k, ts in stamps.items():
        gaps = []
        slices = []
        for a, b in pairwise(ts):
            count = bisect_right(turns, b)-bisect_right(turns, a)
            slices.append(count)
            gaps.append(b-a)
            (blocked if count else clean).append(b-a)
            if (b-a)/1e6 > worst["ms"]:
                inside = row["prefill"][bisect_right(turns, a):bisect_right(turns, b)]
                worst = dict(ms=(b-a)/1e6, key=k, previous_output=len(gaps), turns=count,
                             prefill_ms=sum(y-x for *_, x, y in inside)/1e6)
        all_gaps.extend(gaps)
        requests[k] = dict(queue_ms=(row["first_dispatch_ns"][k]-submit[k])/1e6,
                           ttft_ms=(ts[0]-submit[k])/1e6, completion_ms=(ts[-1]-submit[k])/1e6,
                           tpot_ms=sum(gaps)/len(gaps)/1e6, itl=distribution(gaps),
                           max_prefill_turns=max(slices), with_prefill=sum(bool(x) for x in slices))
    result = dict(seconds=row["elapsed_ns"]/1e9, tok_s=sum(map(len, stamps.values()))*1e9/row["elapsed_ns"],
                  max_intervening_decodes=peers, requests=requests, intervals=len(all_gaps), worst=worst,
                  itl=distribution(all_gaps), with_prefill=len(blocked),
                  queue=distribution([row["first_dispatch_ns"][k]-submit[k] for k in stamps]),
                  contended=distribution(blocked) if blocked else None,
                  without_prefill=distribution(clean), ttft=distribution([ts[0]-submit[k] for k, ts in stamps.items()]),
                  max_prefill_turns=max(r["max_prefill_turns"] for r in requests.values()))
    if row["mixed"]:
        active = {k: v for k, v in stamps.items() if k != "long"}
        start, stop = submit["long"], stamps["long"][0]
        first_done = min(ts[-1] for ts in active.values())
        result["while_long_prefills"] = overlap(active, start, min(first_done, stop))
        gaps_by_key = {k: [b-a for a, b in pairwise(ts) if a < stop and b > start] for k, ts in active.items()}
        result["short_itl_during_long"] = distribution([gap for gaps in gaps_by_key.values() for gap in gaps])
        result["short_intervals"] = sum(map(len, gaps_by_key.values()))
        result["during_long_per_stream"] = {k: distribution(gaps) for k, gaps in gaps_by_key.items()}
        result["common"] = overlap(stamps, stop, min(ts[-1] for ts in stamps.values())) if stop < first_done else None
    else:
        waves = []
        for i in range(len(stamps)//slots):
            keys = [f"{i}.{j}" for j in range(slots)]
            active = {k: stamps[k] for k in keys}
            start, stop = max(ts[0] for ts in active.values()), min(ts[-1] for ts in active.values())
            window = None if staggered and start >= stop else overlap(active, start, stop)
            mid = [s for s in row["samples"] if s["key"] in active and s["index"] == len(active[s["key"]])//2]
            if len(mid) != slots or {s["key"] for s in mid} != set(keys):
                raise ValueError("missing snapshots")
            if any(s["active"] != slots for s in mid):
                if staggered:
                    waves.append(dict(window=window, mid_median=None))
                    continue
                raise ValueError("missing full-load snapshots")
            waves.append(dict(window=window, mid_median={k: median(s[k] for s in mid) for k in
                              ("allocated", "reserved", "device_used", "rss", "graphs", "pages", "tail_tokens")}))
        result["waves"] = waves
        result["mid_span_bytes"] = None if any(w["mid_median"] is None for w in waves) else {
            k: max(w["mid_median"][k] for w in waves)-min(w["mid_median"][k] for w in waves)
            for k in ("allocated", "reserved", "device_used", "rss")
        }
    return result


def report(data: dict[str, Any], controls: Path) -> dict[str, Any]:
    raw = controls.read_bytes()
    if sha256(raw).hexdigest() != data["control_sha256"]:
        raise ValueError("control digest mismatch")
    rows = data["rows"]
    if [(r["audit"], r["mixed"]) for r in rows] != [(True, True), (True, False), (False, True), (False, False)]:
        raise ValueError("missing audits or timed runs")
    n = data["slots"]
    limit = json.loads(raw)["environment"]["output_tokens"]
    for i, row in enumerate(rows):
        count = n if row["mixed"] else n*(2 if row["audit"] else data["waves"])
        stats = row["stats"]
        if (len(row["jobs"]) != count or stats["paired_steps"] or stats["free_pages"] != stats["total_pages"]
                or any(stats[k] for k in ("active", "waiting", "reserved_pages", "assigned_pages", "state_slots",
                                           "active_handles", "reserved_tokens", "occupied_slots"))
                or set(row["slots"].values()) != set(range(n))):
            raise ValueError("incorrect load, joint execution, or incomplete drain")
        if not row["audit"] and (set(row["tokens_ns"]) != set(row["jobs"])
                or any(len(ts) != limit for ts in row["tokens_ns"].values())
                or not set(row["jobs"].values()) <= set(rows[i-2]["jobs"].values())):
            raise ValueError("incomplete trace or unaudited prompt")
    return dict(slots=n, layers=data["layers"], drains=[r["drained"] for r in rows],
                after_warmup_delta={k: rows[-1]["drained"][k]-rows[1]["drained"][k]
                                    for k in ("allocated", "reserved", "device_used", "rss", "caches", "graphs")},
                mixed=describe(rows[2], n), sustained=describe(rows[3], n))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--slots", type=int, nargs="+", choices=(4, 8), default=[4, 8])
    args = parser.parse_args()
    for n in args.slots:
        data = json.loads((args.directory / f"slots-{n}.json").read_text())
        result = report(data, args.directory / "controls.json")
        (args.directory / f"report-{n}.json").write_text(json.dumps(result, indent=2)+"\n")
        print(n, result["mixed"]["itl"], result["sustained"]["itl"])


if __name__ == "__main__":
    main()
