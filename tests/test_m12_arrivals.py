"""Live sampling math and offline checks for wall-clock M12 workloads."""

import json
from pathlib import Path
import struct
from typing import Any

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
ARCHIVE = BENCH/"results/2026-12-15/m12/arrival"


@pytest.fixture(autouse=True)
def imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(BENCH))


def test_metrics_format_and_wrap() -> None:
    from m12_meter import read_metrics
    from report_m12_meter import unwrap

    buf = bytearray(264)
    struct.pack_into("<HBB", buf, 0, 264, 3, 0)
    struct.pack_into("<H", buf, 42, 91)
    struct.pack_into("<HH", buf, 94, 16, 65535)
    struct.pack_into("<I", buf, 256, 1_000_000)
    assert read_metrics(bytes(buf)) == (91, 16, 65535, 1_000_000)
    assert unwrap(65533, 16, 0.04) == 65552
    assert unwrap(2*65536+15, 65535, 0.04) == 131071
    with pytest.raises(ValueError, match="uncertain"):
        unwrap(70000, 4465, 0.4)
    with pytest.raises(ValueError, match="u16"):
        unwrap(0, 65536, 0.04)
    buf[2] = 2
    with pytest.raises(ValueError, match="v3.0"):
        read_metrics(bytes(buf))
    with pytest.raises(ValueError, match="v3.0"):
        read_metrics(b"")


def test_time_weighted_bandwidth_and_clipped_edges(tmp_path: Path) -> None:
    from report_m12_meter import Meter

    path = tmp_path/"test.csv"
    times = list(range(400))
    times[201:] = [t+1 for t in times[201:]]
    path.write_text("ns,gfx_pct,read_u16,write_u16,alpha_us,read_ns\n"+"".join(
        f"{t*40000000},{50 if t==202 else 0},{5000 if t==202 else 1000},2000,1000000,10\n" for t in times))
    meter = Meter(path)
    result = meter.window(201*40000000, 203*40000000)
    assert result["gfx_pct"] == pytest.approx(31.25)
    assert result["total_gbs"] == pytest.approx(5.5)
    with pytest.raises(ValueError, match="outside"):
        meter.window(0, meter.times[-1])
    path.write_text(path.read_text().replace(",1000,2000,", ",23000,2000,"))
    with pytest.raises(ValueError, match="quiet"):
        Meter(path)


def test_workloads() -> None:
    from m12_arrivals import plan, recipe

    assert plan(4, "burst") == plan(8, "burst")
    assert plan(4, "late")["long"][0] == 9000
    assert plan(8, "late")["long"][0] == 26000
    prompts = [recipe(f"branch{i}")[0] for i in range(8)]
    assert len({tuple(p[:2048]) for p in prompts}) == 1
    assert len({tuple(p[2048:]) for p in prompts}) == 8
    assert sum(recipe(name)[1] for name in plan(4, "burst")) == 1248
    with pytest.raises(ValueError):
        plan(16, "burst")
    with pytest.raises(ValueError):
        plan(4, "unknown")


def test_calibration_archive() -> None:
    from report_m12_meter import calibration

    data = calibration(ARCHIVE/"calibration.json")
    assert data == json.loads((ARCHIVE/"calibration.report.json").read_bytes())
    assert min(data["meter"]["crossings"]) > 0
    assert all(abs(test["error_pct"]) < 1 for test in data["tests"].values())


def test_submit_all_due_and_wait_for_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace
    import run_m12_multi as multi

    class Engine:
        _max_active = 4
        _requests: dict[str, Any] = {}
        wide_decode = False
        adaptive_decode = False
        steps = 0

        @property
        def next_request(self) -> str | None:
            return next(iter(self._requests), None)

        def submit(self, key: str, tokens: list[int], limit: int, **kwargs: Any) -> str:
            self._requests[key] = SimpleNamespace(lease=SimpleNamespace(slot=0), offset=0, partial=None, limit=limit)
            return key

        def joint_width(self) -> int:
            return 0

        def advance_batch(self) -> list[Any]:
            key = self.next_request
            assert key is not None
            state = self._requests[key]
            index = state.offset
            state.offset += 1
            self.steps += int(index > 0)
            clock[0] += 3_000_000
            reason = None
            if state.offset == state.limit:
                reason = "length"
                del self._requests[key]
            return [SimpleNamespace(request_id=key, attempt_id=key, token_id=index,
                                    token_index=index, finish_reason=reason)]

        def stats(self) -> dict[str, int]:
            return dict(wide_rows=0, decode_steps=self.steps, wide_captures=0, prefill_yields=0)

    clock = [0]
    monkeypatch.setattr(multi, "perf_counter_ns", lambda: clock[0])
    monkeypatch.setattr(multi, "sleep", lambda seconds: clock.__setitem__(0, clock[0]+int(seconds*1e9)))
    monkeypatch.setattr(multi, "memory", lambda engine: {})
    monkeypatch.setattr(multi, "verify_drain", lambda engine: engine.stats())
    monkeypatch.setattr(multi.torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(multi.torch.cuda, "reset_peak_memory_stats", lambda: None)
    arrivals = {"a": (0, "x"), "b": (2, "y"), "c": (2, "z"), "d": (50, "x")}
    limits = dict(a=3, b=2, c=4, d=2)
    refs = {k: {"output_ids": list(range(v))} for k, v in limits.items()}
    row = multi.execute(Engine(), refs, {k: k for k in limits}, {k: [1] for k in limits},
                        limits, mixed=False, audit=False, arrivals=arrivals)
    assert list(row["submitted_ns"].items()) == [("a", 0), ("b", 3000000), ("c", 3000000), ("d", 50000000)]
    assert row["elapsed_ns"] == 56000000


@pytest.mark.parametrize("slots", [4, 8])
def test_arrival_report_and_corruption(slots: int) -> None:
    from report_m12_arrivals import report, verify

    trace = ARCHIVE/f"slots-{slots}.json"
    control = ARCHIVE.parent/"multi/controls.json"
    extra = ARCHIVE/"extra.json"
    result = report(trace, control, extra)
    assert result == json.loads(trace.with_suffix(".report.json").read_bytes())
    assert result["audited"] == 2*(10+slots)
    assert result["timed_outputs"] == 6*(1248+128*slots)
    assert set(result["trials"]) == {"burst/round", "burst/wide", "late/round", "late/wide"}
    assert all(len(rows) == 3 for rows in result["trials"].values())
    assert result["medians"]["burst/wide"]["joint_rows"] > 0
    for key, trials in result["trials"].items():
        for trial, gaps in zip(trials, result["gaps"][key], strict=True):
            assert gaps["p99"]["interval_ms"] == trial["itl_p99_ms"]
            assert gaps["max"]["interval_ms"] == trial["itl_p100_ms"]
            assert min(v["other_ms"] for v in gaps.values()) >= -1e-9
    refs = json.loads(control.read_bytes())["controls"] | json.loads(extra.read_bytes())["controls"]
    row = json.loads(trace.read_bytes())["rows"][0]
    row["submitted_ns"]["branch4"] = 0
    with pytest.raises(ValueError, match="arrival"):
        verify(row, slots, refs)
    row["submitted_ns"]["branch4"] = 1_500_000_000
    row["dispatches"].pop()
    with pytest.raises(ValueError, match="dispatch"):
        verify(row, slots, refs)
    row["output_sha256"]["chat"] = "invalid"
    with pytest.raises(ValueError, match="output"):
        verify(row, slots, refs)


@pytest.mark.parametrize("slots", [4, 8])
def test_adaptive_trace_replay(slots: int) -> None:
    from report_m12_arrivals import replay_groups, report

    source = ARCHIVE.parent/"adaptive"/f"slots-{slots}.json"
    result = report(source, ARCHIVE.parent/"multi/controls.json", ARCHIVE/"extra.json")
    assert result == json.loads(source.with_suffix(".report.json").read_text())
    assert result["audited"] == 3*(10+slots)
    assert result["timed_outputs"] == 9*(1248+128*slots)
    for scenario in ("burst", "late"):
        series = result["trials"][scenario+"/boundary"]
        assert len(series) == 3
        assert all(r["multiple_turns"] == 0 and r["max_turns"] == 1 for r in series)
    rows = json.loads(source.read_text())["rows"]
    assert {int(k) for r in rows if r["audit"] for k, v in r["widths"].items() if v} == set(range(2, slots+1))
    assert result["groups"]["stable"]["retained"] <= 24
    rows[0]["captures"] += 1
    with pytest.raises(ValueError, match="accounting"):
        replay_groups(rows, slots, 24, stable=True)
