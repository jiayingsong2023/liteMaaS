"""Validate and integrate Linux gpu_metrics v3.0 records for the Radeon 8060S."""

from bisect import bisect_left, bisect_right
import csv
from itertools import pairwise
import json
from math import exp
from pathlib import Path
from typing import Any


def unwrap(previous: int, sample: int, elapsed_s: float) -> int:
    """Nearest branch of the 16-bit MB/s reading. Requires high cadence and a quiet anchor."""
    if not 0 <= sample < 65536:
        raise ValueError("invalid u16")
    delta = (sample-previous+32768) % 65536-32768
    value = previous+delta
    # Reject if the one-second filter could also have reached an adjacent
    # branch, even allowing 300 GB/s of input and the preceding read time.
    bound = 300000*(1-exp(-elapsed_s))
    if abs(delta) >= 65536-bound or abs(delta) >= 30000 or not 0 <= value <= 300000:
        raise ValueError(f"uncertain bandwidth reconstruction {previous} -> {sample}")
    return value


class Meter:
    def __init__(self, path: Path) -> None:
        with path.open() as stream:
            header, *rows = csv.reader(stream)
        if header != ["ns", "gfx_pct", "read_u16", "write_u16", "alpha_us", "read_ns"] or len(rows) < 352:
            raise ValueError("incomplete telemetry")
        # Start after the six-second decay of any load preceding the collector.
        self.times: list[int] = []
        self.values: list[tuple[int, int, int]] = []
        reads = writes = 0
        self.wraps = [0, 0]
        previous_begin = 0
        for raw in rows[150:]:
            ns, busy, r, w, alpha, duration = map(int, raw)
            if alpha != 1_000_000 or not 0 <= busy <= 100 or duration < 0:
                raise ValueError("bad telemetry or changed smoothing")
            if self.times and ns-duration <= self.times[-1]:
                raise ValueError(f"unsafe sampling gap at {ns}")
            old = reads, writes
            gap = (ns-previous_begin)/1e9 if previous_begin else 0.0
            reads, writes = unwrap(reads, r, gap), unwrap(writes, w, gap)
            previous_begin = ns-duration
            for i, value in enumerate((reads, writes)):
                self.wraps[i] += int(value//65536 != old[i]//65536)
            self.times.append(ns)
            self.values.append((busy, reads, writes))
        if any(max(r, w) > 20000 for _, r, w in self.values[:20]+self.values[-20:]):
            raise ValueError("missing quiet bookend or uncorrected wrap")

    def window(self, start: int, end: int) -> dict[str, float]:
        """Weight by elapsed time, clipping the two edge intervals."""
        if not self.times[0] <= start < end <= self.times[-1]:
            raise ValueError("window outside telemetry")
        left = bisect_right(self.times, start)-1
        right = bisect_left(self.times, end)
        sums = [0., 0., 0.]
        for i in range(left, right):
            t, u = self.times[i:i+2]
            a, b = max(start, t), min(end, u)
            fraction = ((a-t)+(b-t))/(2*(u-t))
            for j, (x, y) in enumerate(zip(self.values[i], self.values[i+1], strict=True)):
                sums[j] += (b-a)*(x+fraction*(y-x))
        busy, read, write = [s/(end-start) for s in sums]
        return dict(gfx_pct=busy, read_gbs=read/1000, write_gbs=write/1000,
                    total_gbs=(read+write)/1000, intervals=right-left)

    def summary(self) -> dict[str, Any]:
        return dict(samples=len(self.times), max_gap_ms=max(b-a for a, b in pairwise(self.times))/1e6,
                    crossings=self.wraps, idle=self.window(self.times[-1]-2_000_000_000, self.times[-1]))


def calibration(path: Path) -> dict[str, Any]:
    meter = Meter(path.with_suffix(".csv"))
    tests = {}
    for name, row in json.loads(path.read_text()).items():
        start, end = row["start"], row["end"]
        # The one-second exponential filter is essentially settled after five seconds.
        idle = meter.window(start-2_000_000_000, start)
        steady = meter.window(start+5_000_000_000, end)
        expected = (row["read_bytes"]+row["write_bytes"])/(end-start)
        measured = steady["total_gbs"]-idle["total_gbs"]
        tests[name] = dict(expected_gbs=expected, measured_gbs=measured, idle=idle, steady=steady,
                           error_pct=100*(measured/expected-1))
    if set(tests) != {"read", "copy", "add", "write"} or any(abs(x["error_pct"]) > 10 for x in tests.values()):
        raise ValueError(f"bandwidth calibration failed {tests}")
    return dict(meter=meter.summary(), tests=tests)


if __name__ == "__main__":
    import sys

    source = Path(sys.argv[1])
    source.with_suffix(".report.json").write_text(json.dumps(calibration(source), indent=2)+"\n")
