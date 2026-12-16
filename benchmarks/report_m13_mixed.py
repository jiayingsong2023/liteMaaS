"""Validate M13.5 raw service traces and compare paired runs without a GPU."""

import argparse
from bisect import bisect_right
from hashlib import sha256
from itertools import pairwise
import json
from pathlib import Path
from statistics import median
from typing import Any

from m12_arrivals import plan, recipe, references
from report_m12_arrivals import verify
from report_m13_policy import _audit
from run_m12 import distribution
from run_m13_mixed import CAPACITY, MODES, order


def validate(row: dict[str, Any], data: dict[str, Any], refs: dict[str, Any]) -> None:
    n, mode = data["slots"], row["mode"]
    verify(row, n, refs)
    cache = row["cache"]
    before, after = cache["retained"], row["stats"]
    restored = cache["restored"]
    audit = row["trial"] == 0
    stamps = row["tokens_ns"]
    if (row["audit"] != audit or not row["wide"] or row["arm"] != "boundary"
            or row["elapsed_ns"] != max(ts[-1] for ts in stamps.values())
            or set(restored) != stamps.keys() or set(cache["saved_pages"]) != stamps.keys()):
        raise ValueError("inconsistent audit, work or timing")
    chunks = 0
    expected = {}
    for key, skipped in restored.items():
        # Only the second wave shares an aligned prefix with a previous tenant-local request.
        eligible = key in ("branch4", "branch5", "branch6", "branch7")
        if skipped != (2048 if eligible and mode != "off" else 0):
            raise ValueError("unexpected tenant-local reuse")
        chunks += (len(recipe(key)[0])-skipped+2047)//2048
        if audit:
            ref = refs[key]
            indices = data["qsa"][key]
            if len(indices) != ref["prefill_qsa"]["calls"] or len(ref["cache"]) != 132:
                raise ValueError("incomplete control")
            expected[key] = _audit(dict(ref, prefill_qsa=indices), skipped)
    if expected != cache["audit_sha256"]:
        raise ValueError("bit audit changed")
    if row["chunks"] != chunks or row["yields"] + chunks != len(row["prefill"]):
        raise ValueError("inconsistent executed chunks")
    if (any(after.get(k, 0) for k in ("page_pins", "pinned_pages", "prefix_entries", "prefix_bytes",
                                     "prefix_hot_bytes", "prefix_recurrent_bytes"))
            or before["pinned_pages"] != before["assigned_pages"]
            or before["free_pages"]+before["pinned_pages"] != before["total_pages"]):
        raise ValueError("incorrect page ownership")
    shared = mode in ("shared", "slru")
    if (not shared and (any(cache["saved_pages"].values()) or before["page_pins"])
            or any(v < 0 or v > sum(restored.values())//16 for v in cache["saved_pages"].values())):
        raise ValueError("invalid active page savings")
    if mode == "off":
        if "prefix_hits" in before:
            raise ValueError("cache enabled in control")
        return
    if (before["prefix_hits"] != sum(bool(v) for v in restored.values())
            or before["prefix_skipped_tokens"] != sum(restored.values())
            or before["prefix_hits"]+before["prefix_misses"] != len(stamps)
            or before["prefix_invalid"] or before["prefix_rejected"]):
        raise ValueError("inconsistent cache counters")
    if (before["prefix_bytes"] != before["prefix_packed_bytes"]+before["pinned_pages"]*before["page_bytes"]
            or not 0 < before["prefix_bytes"] <= before["prefix_peak_bytes"] <= CAPACITY
            or before["prefix_hot_bytes"] > CAPACITY//2
            or before["prefix_recurrent_bytes"] != before["prefix_entries"]*(60 << 20)
            or shared and before["page_pins"] != before["prefix_entries"]):
        raise ValueError("cache accounting mismatch")
    late = row["scenario"] == "late"
    if (before["prefix_omitted"] != (6 if late and mode == "slru" else 0)
            or before["prefix_promotions"] != (4 if not late and mode == "slru" else 0)
            or before["prefix_published"] != (n+14-before["prefix_omitted"] if late else 6)
            or before["prefix_entries"]+before["prefix_evictions"] != before["prefix_published"]):
        raise ValueError("wrong checkpoint policy")


def samples(row: dict[str, Any]) -> dict[str, list[int]]:
    stamps = row["tokens_ns"]
    start = {k: ms*10**6 for k, (ms, _) in row["arrivals"].items()}
    result = dict(ttft=[ts[0]-start[k] for k, ts in stamps.items()],
                  queue=[t-start[k] for k, t in row["first_dispatch_ns"].items()],
                  latency=[ts[-1]-start[k] for k, ts in stamps.items()],
                  itl=[b-a for ts in stamps.values() for a, b in pairwise(ts)])
    if "long" in stamps:
        result["long_ttft"] = [stamps["long"][0]-start["long"]]
    else:
        for wave in (0, 1):
            keys = [f"branch{i}" for i in range(wave*4, wave*4+4)]
            result[f"wave{wave}_ttft"] = [stamps[k][0]-start[k] for k in keys]
    return result


def metrics(row: dict[str, Any]) -> dict[str, float]:
    stamps = row["tokens_ns"]
    count = sum(map(len, stamps.values()))
    stats = row["cache"]["retained"]
    turns = [step[-1] for step in row["prefill"]]
    if any(bisect_right(turns, b)-bisect_right(turns, a) > 1
           for ts in stamps.values() for a, b in pairwise(ts)):
        raise ValueError("multiple Prefill turns in a Decode gap")
    result = dict(tok_s=count*1e9/row["elapsed_ns"], seconds=row["elapsed_ns"]/1e9,
                  prefill_s=sum(b-a for a, b, w in row["dispatches"] if not w)/1e9,
                  decode_s=sum(b-a for a, b, w in row["dispatches"] if w)/1e9,
                  peak_gib=row["drained"]["peak_allocated"]/2**30,
                  saved_pages=max(row["cache"]["saved_pages"].values()),
                  pinned_pages=stats["pinned_pages"], captures=row["captures"], chunks=row["chunks"],
                  hits=stats.get("prefix_hits", 0), skipped=stats.get("prefix_skipped_tokens", 0),
                  evictions=stats.get("prefix_evictions", 0), hot_hits=stats.get("prefix_hot_hits", 0),
                  restore_ms=stats.get("prefix_restore_ns", 0)/1e6, publish_ms=stats.get("prefix_publish_ns", 0)/1e6,
                  charged_mib=stats.get("prefix_peak_bytes", 0)/2**20,
                  recurrent_mib=stats.get("prefix_recurrent_bytes", 0)/2**20)
    for key, values in samples(row).items():
        result.update({key+"_"+name: value for name, value in distribution(values).items()})
    return result


def summarize(data: dict[str, Any], controls: Path, extra: Path) -> dict[str, Any]:
    if data["controls"] != [sha256(p.read_bytes()).hexdigest() for p in (controls, extra)]:
        raise ValueError("control digest mismatch")
    refs = references(controls, extra, data["environment"])
    n, rounds, scenarios = data["slots"], data["rounds"], data["scenarios"]
    schedule = [(t, s, m) for t in range(rounds+1) for s in scenarios for m in order(t)]
    if (rounds < 1 or data["capacity"] != CAPACITY or data["layers"] != 4
            or not scenarios or len(scenarios) != len(set(scenarios))
            or schedule != [(r["trial"], r["scenario"], r["mode"]) for r in data["rows"]]):
        raise ValueError("incomplete or changed paired schedule")
    previous: dict[str, dict[str, int]] = {}
    for row in data["rows"]:
        validate(row, data, refs)
        owner = row["mode"] if data.get("isolate_modes") else "common"
        stats, prior = row["stats"], previous.get(owner, {})
        for field, delta in (("wide_captures", row["captures"]), ("prefill_chunks", row["chunks"]),
                             ("handoffs", len(row["jobs"])),
                             ("decode_steps", sum(row["limits"].values())-len(row["jobs"]))):
            if stats[field] - prior.get(field, 0) != delta:
                raise ValueError("inconsistent runtime counters")
        previous[owner] = stats
    report = {}
    for trace in scenarios:
        names = plan(n, trace)
        summary: dict[str, Any] = dict(requests=len(names), inputs=sum(len(recipe(k)[0]) for k in names),
                                       outputs=sum(recipe(k)[1] for k in names))
        for mode in MODES:
            rows = [r for r in data["rows"] if r["scenario"] == trace and r["mode"] == mode and not r["audit"]]
            runs = [metrics(row) for row in rows]
            center = {k: median(r[k] for r in runs) for k in runs[0]}
            series = [samples(row) for row in rows]
            pooled = {k: distribution([v for sample in series for v in sample[k]]) for k in series[0]}
            tenants = sorted({tenant for _, tenant in names.values()})
            tenant_queue = {
                tenant: distribution([r["first_dispatch_ns"][k]-ms*10**6
                                      for r in rows for k, (ms, t) in names.items() if t == tenant])
                for tenant in tenants
            }
            arm = dict(medians=center, pooled=pooled, tenant_queue=tenant_queue, rounds=runs)
            if mode != "off":
                baseline = summary["off"]["rounds"]
                arm["paired_pct"] = {
                    metric: [100*(run[metric]/base[metric]-1) for run, base in zip(runs, baseline, strict=True)]
                    for metric in ("tok_s", "ttft_p50_ms", "ttft_p95_ms", "latency_p95_ms",
                                   "itl_p95_ms", "itl_p99_ms", "itl_p100_ms")}
            summary[mode] = arm
        report[trace] = summary
    return dict(slots=n, rounds=rounds, isolated=data.get("isolate_modes", False), traces=report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("raw", "controls", "extra"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.raw.read_bytes()), args.controls, args.extra), indent=2))


if __name__ == "__main__":
    main()
