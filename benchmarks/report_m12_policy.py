"""Check ordered joint rows and summarize matched M12 policy experiments."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from typing import Any

from report_m12_multi import describe


def policy_report(data: dict[str, Any], controls: Path) -> dict[str, Any]:
    raw = controls.read_bytes()
    if data["control_sha256"] != sha256(raw).hexdigest():
        raise ValueError("control mismatch")
    n = data["slots"]
    limit = json.loads(raw)["environment"]["output_tokens"]
    seen = set()
    metrics: dict[str, list[dict[str, float]]] = defaultdict(list)
    drains = []
    previous_steps = 0
    for row in data["rows"]:
        # The first four-slot scalar trial used an enabled flag.
        policy = row.get("policy") or ("round" if row["enabled"] else "single")
        key = ("mixed" if row["mixed"] else "refill") + "/" + policy
        stats = row["stats"]
        if (stats["free_pages"] != stats["total_pages"] or stats["active"] or stats["waiting"]
                or stats["state_slots"] or stats["reserved_pages"] or stats["active_handles"]):
            raise ValueError("not drained")
        drains.append(row["drained"])
        total = len(row["jobs"])*(limit-1)
        if stats["decode_steps"]-previous_steps != total:
            raise ValueError("missing steps")
        previous_steps = stats["decode_steps"]
        joint = row.get("joint_rows", 0)
        if bool(joint) != (policy == "wide"):
            raise ValueError("unexpected execution width")
        if row["audit"]:
            if row.get("observed_rows", 0) != joint:
                raise ValueError("joint audit missing")
            seen.add(key)
            continue
        if (key not in seen or len(row["tokens_ns"]) != len(row["jobs"])
                or any(len(ts) != limit for ts in row["tokens_ns"].values())
                or sum(len(keys) for _, keys in row.get("batches", [])) != joint):
            raise ValueError("incomplete timing or audit")
        view = describe(row, n)
        record = dict(trial=row["trial"], seconds=view["seconds"], tok_s=view["tok_s"],
                      joint_rows=joint, joint_fraction=joint/total, captures=row.get("captures", 0),
                      itl_p95=view["itl"]["p95_ms"], itl_p99=view["itl"]["p99_ms"],
                      max_gap=view["worst"]["ms"], max_turns=view["max_prefill_turns"],
                      max_peers=view["max_intervening_decodes"], peak_bytes=row["drained"]["peak_allocated"])
        if row["mixed"]:
            active = [v for k, v in view["requests"].items() if k != "long"]
            record.update(long_ttft_s=view["requests"]["long"]["ttft_ms"]/1000,
                          last_short_s=max(v["completion_ms"] for v in active)/1000,
                          short_p95=view["short_itl_during_long"]["p95_ms"],
                          short_p99=view["short_itl_during_long"]["p99_ms"],
                          short_max=view["short_itl_during_long"]["p100_ms"],
                          jain=view["while_long_prefills"]["jain"],
                          early=sum(ts[-1] < row["tokens_ns"]["long"][0] for ts in row["tokens_ns"].values()))
        else:
            record.update(jain=min(w["window"]["jain"] for w in view["waves"]),
                          all_ready_tok_s=median(w["window"]["tok_s"] for w in view["waves"]),
                          ttft_p95=view["ttft"]["p95_ms"])
        metrics[key].append(record)
    counts = {key: [r["trial"] for r in series] for key, series in metrics.items()}
    if not counts or set(counts) != seen or any(seq != list(range(1, len(next(iter(counts.values())))+1))
                                              for seq in counts.values()):
        raise ValueError("unmatched arms")
    medians = {k: {field: median(r[field] for r in series) for field in series[0] if field != "trial"}
               for k, series in metrics.items()}
    faults = data.get("faults", [])
    interrupted = 0
    for row in faults:
        stats = row["stats"]
        if (stats["active"] or stats["waiting"] or stats["free_pages"] != stats["total_pages"]
                or any((len(ts) < limit) != (k in row["interrupted"]) for k, ts in row["tokens_ns"].items())):
            raise ValueError("failed recovery")
        interrupted += len(row["interrupted"])
        drains.append(row["drained"])
    active_ns = sum(row["elapsed_ns"] for row in data["rows"] if not row["audit"]) + sum(
        row["elapsed_ns"] for row in faults)
    if active_ns != data.get("active_ns", active_ns):
        raise ValueError("inconsistent duration")
    return dict(slots=n, active_seconds=active_ns/1e9, medians=medians, trials=metrics,
                audit_requests=sum(len(row["jobs"]) for row in data["rows"] if row["audit"]),
                timed_requests=sum(len(row["jobs"]) for row in data["rows"] if not row["audit"]),
                fault_modes=Counter(row["mode"] for row in faults), interrupted=interrupted,
                recovery_completed=sum(len(row["tokens_ns"]) for row in faults)-interrupted,
                fault_outputs=sum(len(ts) for row in faults for ts in row["tokens_ns"].values()),
                drains=drains)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", required=True, type=Path)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.traces:
        report = policy_report(json.loads(path.read_text()), args.controls)
        path.with_suffix(".report.json").write_text(json.dumps(report, indent=2)+"\n")
        print(path.name, report["active_seconds"], report["medians"])


if __name__ == "__main__":
    main()
