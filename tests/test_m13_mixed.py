"""Check the M13.5 data, including the tenant, rotation and cold-path controls."""

import json
from pathlib import Path
from typing import Any

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
ARCHIVE = BENCH / "results/2026-12-16/m13"
M12 = BENCH / "results/2026-12-15/m12"
CONTROLS = M12 / "multi/controls.json"
EXTRA = M12 / "arrival/extra.json"


@pytest.fixture(autouse=True)
def imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(BENCH))


def test_balanced_positions_and_predecessors() -> None:
    from itertools import pairwise, permutations
    from run_m13_mixed import MODES, order

    assert order(0)[0] == "off"
    timed = [order(i) for i in range(1, 5)]
    assert all(set(column) == set(MODES) for column in zip(*timed, strict=True))
    assert {pair for row in timed for pair in pairwise(row)} == set(permutations(MODES, 2))


@pytest.mark.parametrize("slots", [4, 8])
@pytest.mark.parametrize("trace", ["burst", "late"])
def test_mixed_evidence(slots: int, trace: str) -> None:
    from report_m13_mixed import summarize

    raw = json.loads((ARCHIVE / f"{trace}-{slots}.json").read_bytes())
    report = summarize(raw, CONTROLS, EXTRA)
    assert report["rounds"] == 4 and report["slots"] == slots
    summary = report["traces"][trace]
    assert summary["outputs"] == (1248 if trace == "burst" else slots*128)
    for mode in ("off", "private", "shared", "slru"):
        arm = summary[mode]
        assert len(arm["rounds"]) == 4
        if mode != "off":
            for base, run, delta in zip(summary["off"]["rounds"], arm["rounds"],
                                        arm["paired_pct"]["tok_s"], strict=True):
                assert delta == pytest.approx(100*(base["seconds"]/run["seconds"]-1))
        for run in arm["rounds"]:
            assert run["skipped"] == (8192 if trace == "burst" and mode != "off" else 0)
            assert run["ttft_p50_ms"] <= run["ttft_p95_ms"] <= run["latency_p95_ms"]
            assert run["itl_p95_ms"] <= run["itl_p99_ms"] <= run["itl_p100_ms"]
    if trace == "late":
        assert summary["slru"]["medians"]["charged_mib"] < summary["shared"]["medians"]["charged_mib"]


@pytest.mark.parametrize("path,value,error", [
    (("cache", "restored", "branch0"), 2048, "tenant-local"),
    (("cache", "audit_sha256", "branch4"), "bad", "audit"),
    (("cache", "retained", "prefix_hits"), 9, "counters"),
    (("cache", "retained", "prefix_bytes"), 9, "accounting"),
    (("stats", "page_pins"), 1, "ownership"),
    (("chunks",), 19, "chunks"),
    (("arrivals", "doc"), [0, "1"], "arrival"),
    (("mode",), "private", "schedule"),
])
def test_reject_mismatched_replay(path: tuple[str, ...], value: Any, error: str) -> None:
    from report_m13_mixed import summarize

    data = json.loads((ARCHIVE / "burst-4.json").read_bytes())
    row = data["rows"][2]
    assert row["mode"] == "shared" and row["audit"]
    for name in path[:-1]:
        row = row[name]
    row[path[-1]] = value
    with pytest.raises(ValueError, match=error):
        summarize(data, CONTROLS, EXTRA)


def test_latency_includes_late_submission() -> None:
    from report_m13_mixed import samples

    row = dict(arrivals={"long": [1, "A"]}, submitted_ns={"long": 2_000_000},
               first_dispatch_ns={"long": 3_000_000}, tokens_ns={"long": [4_000_000, 6_000_000]})
    ns = samples(row)
    assert ns["ttft"] == [3_000_000] and ns["latency"] == [5_000_000]
    assert ns["queue"] == ns["itl"] == [2_000_000]


def test_warm_graph_control() -> None:
    from report_m13_mixed import summarize

    raw = json.loads((ARCHIVE / "isolated-8.json").read_bytes())
    comparison = summarize(raw, CONTROLS, EXTRA)
    assert comparison["isolated"] and comparison["slots"] == 8
    for mode in ("off", "private", "shared", "slru"):
        arm = comparison["traces"]["burst"][mode]
        assert set(arm["tenant_queue"]) == {"0", "1", "2", "3"}
        assert all(run["captures"] == 0 for run in arm["rounds"])
    raw["isolate_modes"] = False
    with pytest.raises(ValueError, match="runtime counters"):
        summarize(raw, CONTROLS, EXTRA)
