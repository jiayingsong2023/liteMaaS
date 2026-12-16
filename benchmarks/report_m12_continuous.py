"""Independently replay closed-loop admissions, FIFO output, failed groups and LRU."""

import argparse
from collections import Counter, OrderedDict, deque
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
from statistics import median
from typing import Any

from m12_arrivals import references
from report_m12_policy import check_drain
from run_m12 import distribution
from run_m12_continuous import workload


def replay(row: dict[str, Any], refs: dict[str, Any]) -> dict[str, Any]:
    jobs, arrivals = row["arrivals"], row["submitted_ns"]
    recipes = workload(row["seed"])
    count = len(jobs)
    cut = row["cutoff_ns"]
    records = row["records"]
    if (count != len(arrivals) or count < 24 or arrivals != sorted(arrivals)
            or any(name != recipes[i % len(recipes)] for i, name in enumerate(jobs))
            or (not row["seconds"] and count != row["jobs"])
            or not row["seconds"]*10**9 <= cut < row["elapsed_ns"]
            or records[-1][1] != row["elapsed_ns"]):
        raise ValueError("incomplete workload")
    active: dict[int, int] = {}
    pending: deque[int] = deque()
    ready: deque[int] = deque()
    slots = list(reversed(range(8)))
    batches: OrderedDict[tuple[int, ...], None] = OrderedDict()
    seen: set[tuple[int, ...]] = set()
    evicted: set[tuple[int, ...]] = set()
    recaptured: set[tuple[int, ...]] = set()
    warmed: set[int] = set()
    reuse = 0
    widths: Counter[int] = Counter()
    terminal: dict[str, str] = {}
    stamps: list[list[int]] = [[] for _ in jobs]
    first: dict[int, int] = {}
    admitted = 0
    faults = []
    groups = row.get("limit", 24)
    last = captures = evictions = invalidations = recaptures = hits_after = 0
    joint = live_outputs = live_completed = total_decodes = joint_steps = 0
    turns = max_peers = max_turns = multiple_turns = 0
    previous: dict[int, tuple[int, int, int]] = {}
    last_emission: dict[int, int] = {}
    worst = {"ns": 0}
    with_capture: list[int] = []
    without_capture: list[int] = []
    samples = []
    cold, warm = [], []
    competing: dict[int, int] = {}
    for i, (start, end, kind, keys, physical, emitted, miss, eviction, retained, occupancy) in enumerate(records):
        if not last <= start < end or not keys or len(set(keys)) != len(keys):
            raise ValueError("invalid dispatch")
        last = end
        while admitted < count and arrivals[admitted] <= start:
            pending.append(admitted)
            admitted += 1
        while slots and pending:
            active[pending.popleft()] = slots.pop()
        if (occupancy != len(active) or len(pending) > 8 or (start < cut and occupancy+len(pending) != 16)
                or physical != [active.get(k) for k in keys]):
            raise ValueError("admission, saturation or slot ownership")
        before = len(terminal)
        first.setdefault(keys[0], start)
        if kind == "prefill":
            turns += 1
            if ready:
                competing[i] = end-start
            if len(keys) != 1 or stamps[keys[0]] or emitted not in (0, 1):
                raise ValueError("invalid Prefill")
        elif kind in ("decode", "cancel", "timeout", "error"):
            if any(not ready or ready.popleft() != k for k in keys):
                raise ValueError("Decode FIFO violation")
            if (emitted != (len(keys) if kind == "decode" else 0)
                    or kind in ("cancel", "timeout") and len(keys) != 1):
                raise ValueError("invalid output count")
        else:
            raise ValueError("unknown event")
        if len(keys) > 1:
            if any(jobs[k] == "chat" for k in keys):
                raise ValueError("ineligible batch")
            group = tuple(sorted(physical))
            seen.add(group)
            if miss != int(group not in batches) or eviction != int(miss and len(batches) == groups):
                raise ValueError("LRU mismatch")
            if eviction:
                victim = batches.popitem(last=False)[0]
                evicted.add(victim)
                recaptured.discard(victim)
                evictions += 1
            if miss:
                captures += 1
                reuse += int(row.get("reuse_graph_warmup", False) and len(keys) in warmed)
                if group in evicted:
                    evicted.remove(group)
                    recaptured.add(group)
                    recaptures += 1
                batches[group] = None
            else:
                batches.move_to_end(group)
                hits_after += int(group in recaptured)
            if kind == "decode":
                warmed.add(len(keys))
                (cold if miss else warm).append(end-start)
                widths[len(keys)] += 1
                joint += emitted
                joint_steps += 1
        elif miss or eviction:
            raise ValueError("capture on scalar dispatch")
        if kind == "error":
            warmed.clear()
            if len(keys) < 2 or not ready or len(pending) < len(keys):
                raise ValueError("expected a partial failure with survivors and replacements")
            faults.append(dict(index=i, suffix=list(map(str, ready)),
                               replacements=list(map(str, list(pending)[:len(keys)]))))
            for group in list(batches):
                if set(group).intersection(physical):
                    del batches[group]
                    recaptured.discard(group)
                    invalidations += 1
        if retained != len(batches):
            raise ValueError("inconsistent retained Graph count")
        for k in keys:
            if emitted:
                if kind == "decode":
                    peers, prior_turn, prior_captures = previous[k]
                    max_peers = max(max_peers, total_decodes-peers)
                    max_turns = max(max_turns, turns-prior_turn)
                    multiple_turns += int(turns-prior_turn > 1)
                    intervals = with_capture if captures > prior_captures else without_capture
                    gap = end-stamps[k][-1]
                    intervals.append(gap)
                    if gap > worst["ns"]:
                        prior = last_emission[k]
                        window = records[prior+1:i+1]
                        worst = dict(ns=gap, request=k, previous_record=prior, record=i,
                                     prefill_ns=sum(r[1]-r[0] for r in window if r[2] == "prefill"),
                                     capture_dispatch_ns=sum(r[1]-r[0] for r in window if r[6]))
                    total_decodes += 1
                last_emission[k] = i
                previous[k] = total_decodes, turns, captures
                stamps[k].append(end)
                live_outputs += int(end <= cut)
                if len(stamps[k]) < len(refs[jobs[k]]["output_ids"]):
                    ready.append(k)
                    continue
                live_completed += int(end <= cut)
            elif kind == "prefill":
                continue
            terminal[str(k)] = "length" if emitted else kind
            slots.append(active.pop(k))
            if pending:
                active[pending.popleft()] = slots.pop()
        if len(terminal) != before:
            samples.append((i, len(terminal), retained))
    if (active or pending or ready or admitted != count or terminal != row["terminal"]
            or faults != row["errors"] or sorted(slots) != list(range(8))):
        raise ValueError("incomplete retirement or recovery")
    completed = [k for k, reason in terminal.items() if reason == "length"]
    counts = Counter(terminal.values())
    if row["faults"] != bool(faults) or (faults and (not counts["cancel"] or not counts["timeout"])):
        raise ValueError("fault coverage")
    for i, name in enumerate(jobs):
        ids = refs[name]["output_ids"][:len(stamps[i])]
        if (len(ids) != len(stamps[i]) or not ids
                or sha256(json.dumps(ids).encode()).hexdigest() != row["outputs"][str(i)]):
            raise ValueError("changed output")
    if row["verified"] != (completed if row["audit"] else []) or row["observed"] != (joint if row["audit"] else 0):
        raise ValueError("missing bit comparisons")
    stats = row["stats"]
    check_drain(row, 1+counts["cancel"]+counts["timeout"]+len(faults))
    if max_peers >= 8 or turns != stats["prefill_chunks"]+stats["prefill_yields"] or stats["handoffs"] != count:
        raise ValueError("unbounded rotation or inconsistent Prefill counters")
    if stats.get("joint_warmup_reuses", 0) != reuse:
        raise ValueError("unexpected warmup reuse")
    if ((captures, evictions, len(batches), joint, joint_steps, total_decodes) !=
            tuple(stats[k] for k in ("wide_captures", "joint_evictions", "joint_groups",
                                     "wide_rows", "wide_steps", "decode_steps"))):
        raise ValueError("inconsistent engine totals")
    if samples != [(s["index"], s["done"], s["groups"]) for s in row["samples"]]:
        raise ValueError("missing memory samples")
    for sample in row["samples"]:
        if (not 0 <= sample["pages"] <= stats["peak_pages"] <= stats["total_pages"]
                or not 0 <= sample["tail_tokens"] <= stats["peak_tail_tokens"]
                or records[sample["index"]][1] < cut and (sample["active"], sample["waiting"]) != (8, 8)):
            raise ValueError("inconsistent pool sample")
    live = [s for s in row["samples"] if records[s["index"]][1] < cut and s["groups"] == groups]
    memory = {}
    for field in ("allocated", "reserved", "rss", "device_used"):
        values = [s[field] for s in live]
        if values:
            memory[field] = [values[0], min(values), max(values), values[-1]]
    gaps = [b-a for ts in stamps for a, b in pairwise(ts)]
    live_gaps = [b-a for ts in stamps for a, b in pairwise(ts) if b <= cut]
    quarters = []
    for part in range(4):
        a, b = cut*part//4, cut*(part+1)//4
        interval = [s for s in row["samples"] if a < records[s["index"]][1] <= b]
        steady = [s for s in interval if s["groups"] == groups]
        times = [y-x for ts in stamps for x, y in pairwise(ts) if a < y <= b]
        quarters.append(dict(outputs=sum(a < t <= b for ts in stamps for t in ts),
                             itl=distribution(times) if times else None, samples=len(interval), full=len(steady),
                             median_bytes={field: median(s[field] for s in interval) for field in
                                           ("allocated", "reserved", "device_used", "rss")} if interval else {},
                             full_bytes={field: median(s[field] for s in steady) for field in
                                         ("allocated", "reserved", "device_used", "rss")} if steady else {}))
    summary = dict(requests=count, completed=len(completed), outcomes=counts, failures=len(faults),
                audited=len(row["verified"]), seconds=last/1e9, saturated_s=cut/1e9,
                outputs=sum(map(len, stamps)), tok_s=sum(map(len, stamps))*1e9/last, quarters=quarters,
                saturated_outputs=live_outputs, saturated_tok_s=live_outputs*1e9/cut,
                saturated_completed=live_completed, itl=distribution(gaps), live_itl=distribution(live_gaps),
                max_intervening_decodes=max_peers, max_prefill_turns=max_turns,
                multiple_prefill_turns=multiple_turns, worst=worst,
                intervals_with_capture=len(with_capture),
                itl_with_capture=distribution(with_capture) if with_capture else None,
                itl_without_capture=distribution(without_capture) if without_capture else None,
                queue=distribution([first[int(k)]-arrivals[int(k)] for k in completed]),
                ttft=distribution([stamps[int(k)][0]-arrivals[int(k)] for k in completed]),
                widths={str(k): v for k, v in widths.items()}, joint_rows=joint, joint_pct=100*joint/total_decodes,
                unique_groups=len(seen), captures=captures, evictions=evictions, invalidated=invalidations,
                warmup_reuses=reuse, rejections=stats["admission_rejections"],
                recaptures=recaptures, hits_after_recapture=hits_after, cold=distribution(cold) if cold else None,
                warm=distribution(warm) if warm else None, cold_s=sum(cold)/1e9,
                peak_pages=stats["peak_pages"], free_pages=stats["free_pages"],
                full_cache_samples=len(live), full_cache_bytes=memory, drained=row["drained"])
    if "ple_gathers" in row and competing:
        summary["competing_prefill"] = distribution(list(competing.values()))
        summary["slowest_competing_record"] = max(competing, key=competing.__getitem__)
        if row["ple_gathers"]:
            summary["ple"] = ple_summary(row, competing)
    return summary


def ple_summary(row: dict[str, Any], competing: dict[int, int]) -> dict[str, Any]:
    """Account for host gather calls inside Prefill dispatches with Decode ready."""
    gathers = row["ple_gathers"]
    records = row["records"]
    indices = [g["index"] for g in gathers]
    if len(gathers) != row["stats"]["prefill_chunks"] or indices != sorted(set(indices)):
        raise ValueError("missing or duplicate PLE gather")
    live = []
    for g in gathers:
        i = g["index"]
        if (not 0 <= i < len(records) or records[i][2] != "prefill"
                or g["name"] != "per_layer_token_embd.weight" or g["rows"] <= 0
                or not 0 < g["wall_ns"] <= records[i][1]-records[i][0]
                or min(g["major"], g["input_blocks"], g["cpu_ns"]) < 0):
            raise ValueError("inconsistent PLE measurement")
        if i in competing:
            live.append(g)
    peak = max(live, key=lambda g: g["wall_ns"])
    return dict(calls=len(live), wall_s=sum(g["wall_ns"] for g in live)/1e9,
                cpu_s=sum(g["cpu_ns"] for g in live)/1e9, major=sum(g["major"] for g in live),
                input_blocks=sum(g["input_blocks"] for g in live), slowest=peak,
                slowest_turn_ms=competing[peak["index"]]/1e6)


def report(path: Path, controls: Path, extra: Path) -> dict[str, Any]:
    row = json.loads(path.read_bytes())
    if row["controls"] != [sha256(p.read_bytes()).hexdigest() for p in (controls, extra)]:
        raise ValueError("control mismatch")
    refs = references(controls, extra, json.loads(controls.read_bytes())["environment"])
    return replay(row, refs)


def compare(directory: Path, controls: Path, extra: Path, *, ple: bool = False) -> dict[str, Any]:
    """Match each timed dispatch to both bit-audited executions, ignoring timestamps."""
    arms = ("round", "hint") if ple else ("lru", "reuse")
    trials: dict[str, list[dict[str, float]]] = {arm: [] for arm in arms}
    signature = None
    copies: set[tuple[str | None, int | None]] = set()
    for trial in ("audit", "1", "2", "3"):
        for arm in arms:
            path = directory/f"{arm}-{trial}.json"
            row = json.loads(path.read_bytes())
            result = report(path, controls, extra)
            copies.add((row.get("private_ple_sha256"), row.get("private_ple_bytes")))
            if (row["audit"] != (trial == "audit") or row["seconds"] or row["faults"]
                    or row.get("reuse_graph_warmup", False) != (ple or arm == "reuse")
                    or row.get("prefetch_ple", False) != (arm == "hint")
                    or bool(row.get("ple_gathers")) != (ple and trial == "audit")):
                raise ValueError(f"wrong comparison arm {path.name}")
            if ple and result["multiple_prefill_turns"]:
                raise ValueError(f"repeated Prefill wait {path.name}")
            digest = sha256(json.dumps([row["arrivals"], row["terminal"], row["outputs"],
                                        [r[2:] for r in row["records"]]]).encode()).hexdigest()
            if signature is not None and signature != digest:
                raise ValueError(f"unmatched schedule or outputs {path.name}")
            signature = digest
            if trial != "audit":
                trials[arm].append(dict(seconds=result["seconds"], tok_s=result["tok_s"],
                                        saturated_tok_s=result["saturated_tok_s"], cold_s=result["cold_s"],
                                        warm_p50_ms=result["warm"]["p50_ms"], itl_p95_ms=result["itl"]["p95_ms"],
                                        capture_itl_p99_ms=result["itl_with_capture"]["p99_ms"],
                                        other_itl_p99_ms=result["itl_without_capture"]["p99_ms"],
                                        itl_p99_ms=result["itl"]["p99_ms"], worst_ms=result["itl"]["p100_ms"],
                                        ttft_p95_ms=result["ttft"]["p95_ms"],
                                        peak_reserved=result["drained"]["peak_reserved"]))
                if ple:
                    times = result["competing_prefill"]
                    trials[arm][-1].update(prefill_p99_ms=times["p99_ms"], prefill_max_ms=times["p100_ms"])
    baseline, candidate = arms
    keys = trials[baseline][0].keys()
    medians = {arm: {key: median(t[key] for t in trials[arm]) for key in keys} for arm in arms}
    change = {key: 100*(medians[candidate][key]/medians[baseline][key]-1) for key in keys}
    summary = dict(schedule_and_outputs_sha256=signature, trials=trials, medians=medians, change_pct=change)
    if len(copies) != 1:
        raise ValueError("mismatched PLE copies")
    digest, size = copies.pop()
    if digest is not None or size is not None:
        if not digest or len(digest) != 64 or not size or size < 0:
            raise ValueError("invalid private PLE metadata")
        summary.update(private_ple_sha256=digest, private_ple_bytes=size)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", type=Path, required=True)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--compare", type=Path, help="directory with two audits and three timed pairs")
    parser.add_argument("--ple", action="store_true", help="compare round/hint instead of lru/reuse")
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.traces:
        result = report(path, args.controls, args.extra)
        path.with_suffix(".report.json").write_text(json.dumps(result, indent=2)+"\n")
        print(path.name, result["tok_s"], result["outcomes"], result["captures"], result["evictions"])
    if args.compare:
        summary = compare(args.compare, args.controls, args.extra, ple=args.ple)
        (args.compare/"comparison.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()
