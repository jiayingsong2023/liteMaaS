"""Recheck M13.4 archives against the original controls and summarize matched trials."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from typing import Any


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _audit(control: dict[str, Any], skipped: int) -> str:
    # Each skipped full chunk accounts for one selection per indexed layer.
    report = dict(control, prefill_qsa=control["prefill_qsa"][skipped // 2048 * 10:])
    return sha256(json.dumps(report, sort_keys=True).encode()).hexdigest()


def _drained(stats: dict[str, int]) -> None:
    _check(stats["free_pages"] == stats["total_pages"] and not any(stats[k] for k in (
        "active", "waiting", "reserved_pages", "active_handles", "page_pins", "prefix_bytes",
        "prefix_recurrent_bytes", "prefix_hot_bytes", "prefix_entries",
    )), "retained resources after clear")


def summarize(data: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    _check(data["info"] == reference["info"], "independent controls differ")
    controls = reference["controls"]
    duplicate = data["duplicate"]
    for key, skipped in (("a", 0), ("b", 2048)):
        _check(duplicate["audits"][key] == _audit(controls["4096"], skipped), "publisher audit changed")
    idle = duplicate["idle"]
    _check((idle["prefix_duplicates"], idle["prefix_published"], idle["page_pins"],
            idle["pinned_pages"], idle["prefill_chunks"]) == (1, 2, 2, 256, 3), "duplicate retained")
    _drained(duplicate["drained"])

    intervals, pages, paired = {}, {}, {}
    scans: dict[str, list[dict[str, Any]]] = {}
    timed = []
    audited = 2
    for trial in data["trials"]:
        rows, stats, cap = trial["rows"], trial["drained"], trial["capacity"]
        trace, policy, block = trial["trace"], trial["policy"], trial["block"]
        _drained(stats)
        for r in rows:
            name, skip = r["case"], r["skipped"]
            length, outputs, _ = data["info"]["prompts"][name]
            _check(0 <= skip <= length and skip % 2048 == 0 and r["outputs"] == outputs
                   and r["chunks"] == (length - skip + 2047) // 2048, "wrong skipped work")
            _check(r["free_pages"] + r["pinned_pages"] == r["total_pages"]
                   and r["retained"] == r["packed"] + r["pinned_pages"] * stats["page_bytes"]
                   and r["prefix_recurrent_bytes"] == r["entries"] * (60 << 20)
                   and r["prefix_hot_bytes"] <= cap // 2 and r["retained"] <= cap,
                   "wrong physical charge")
            _check(r["audited"] == (block == 0), "mixed audit and timing")
            if r["audited"]:
                _check(r["audit_sha256"] == _audit(controls[name], skip), "bit audit changed")
                audited += 1
        first, last = rows[0], rows[-1]
        if trace == "interval":
            intervals[trial["checkpoint_tokens"]] = dict(
                checkpoints=first["entries"], recurrent_mib=first["prefix_recurrent_bytes"] / 2**20,
                charged_mib=first["retained"] / 2**20, skipped_on_4096=rows[1]["skipped"],
                skipped_total=sum(r["skipped"] for r in rows))
        elif trace == "pages":
            pages[policy] = dict(evicted=last["prefix_page_evictions"], skipped_on_return=last["skipped"])
        elif trace == "scan" and not block:
            scans[policy] = rows
        else:
            _check(trace == "scan" and policy in scans, "unknown trace")
            fields = ("tenant", "case", "skipped", "chunks", "entries", "prefix_byte_evictions")
            _check(len(rows) == len(scans[policy]) and all(
                all(a[k] == b[k] for k in fields) for a, b in zip(rows, scans[policy], strict=True)
            ), "timed trial differs from audit")
            _check(all(0 < r["ttft_ms"] <= r["elapsed_ms"] for r in rows), "invalid timestamp")
            timed.append((block, policy))
            paired.setdefault(block, {})[policy] = dict(
                total_ms=sum(r["elapsed_ms"] for r in rows), return_ttft_ms=last["ttft_ms"],
                skipped=sum(r["skipped"] for r in rows))
    _check(set(intervals) == {2048, 4096, 8192} and set(pages) == {"lru", "slru"}
           and len(data["trials"]) == 13 and timed == [(1, "lru"), (1, "slru"), (2, "slru"),
                                                     (2, "lru"), (3, "lru"), (3, "slru")],
           "incomplete policy comparison")
    medians = {p: {k: median(pair[p][k] for pair in paired.values())
                   for k in ("total_ms", "return_ttft_ms", "skipped")} for p in scans}
    reduction = 100 * (1 - medians["slru"]["total_ms"] / medians["lru"]["total_ms"])
    return dict(audited=audited, intervals=intervals, pages=pages, scan_pairs=paired,
                scan_medians=medians, scan_time_reduction_pct=reduction)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policies", type=Path)
    parser.add_argument("controls", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.policies.read_text()), json.loads(args.controls.read_text())), indent=2))
