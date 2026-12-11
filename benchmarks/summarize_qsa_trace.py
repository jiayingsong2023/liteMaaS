"""Attribute QSA HIP dispatch timings to enclosing ROCTx phase markers."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator
import csv
import json
from pathlib import Path


def rows(root: Path, kind: str) -> Iterator[dict[str, str]]:
    files = list(root.rglob(f"*_{kind}_trace.csv"))
    if files:
        path, = files
        with path.open() as stream:
            yield from csv.DictReader(stream)


def interval(row: dict[str, str]) -> tuple[int, int]:
    return int(row["Start_Timestamp"]), int(row["End_Timestamp"])


def summarize(root: Path) -> dict[str, Counter[str]]:
    ranges = [
        (*interval(row), row["Function"]) for row in rows(root, "marker_api")
        if row["Domain"] == "MARKER_CORE_RANGE_API"
    ]
    if not ranges:
        raise ValueError("missing ROCTx markers")
    launches = {}
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    for start, end, label in ranges:
        stats[label]["calls"] += 1
        stats[label]["host_ns"] += end - start
    for row in rows(root, "hip_api"):
        start, end = interval(row)
        labels = [label for first, last, label in ranges if first <= start <= last]
        launches[row["Correlation_Id"]] = labels
        if row["Function"] in ("hipMemcpyWithStream", "hipStreamSynchronize", "hipGraphLaunch",
                               "hipLaunchKernel", "hipExtModuleLaunchKernel", "hipModuleLaunchKernel"):
            for label in labels:
                stats[label][row["Function"] + "_calls"] += 1
                stats[label][row["Function"] + "_ns"] += end - start
    for row in rows(root, "kernel"):
        start, end = interval(row)
        for label in launches.get(row["Correlation_Id"], ()):
            stats[label]["kernel_ns"] += end - start
            stats[label]["kernels"] += 1
            if row["Kernel_Name"].startswith(("_indexed_split", "_merge_splits")):
                stats[label]["indexed_peak_vgpr"] = max(stats[label]["indexed_peak_vgpr"], int(row["VGPR_Count"]))
    for row in rows(root, "memory_copy"):
        start, end = interval(row)
        for label in launches.get(row["Correlation_Id"], ()):
            stats[label]["copy_ns"] += end - start
    return dict(stats)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.directory), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
