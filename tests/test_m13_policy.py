"""Replay the M13.4 evidence without loading model weights or requiring ROCm."""

import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"
ARCHIVE = ROOT / "results/2026-12-16/m13"


def read(name: str) -> dict[str, Any]:
    return json.loads((ARCHIVE / name).read_text())


def test_interval_hot_and_page_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(ROOT))
    from report_m13_policy import summarize

    data = read("policies.json")
    reference = read("controls.json")
    result = summarize(data, reference)
    assert result["audited"] == 32
    intervals = result["intervals"]
    assert [intervals[n]["recurrent_mib"] for n in (2048, 4096, 8192)] == [480, 300, 180]
    assert intervals[2048]["skipped_total"] == intervals[4096]["skipped_total"] == 24576
    assert intervals[8192]["skipped_total"] == 22528
    assert result["pages"]["lru"] == dict(evicted=2, skipped_on_return=0)
    assert result["pages"]["slru"] == dict(evicted=1, skipped_on_return=2048)
    for pair in result["scan_pairs"].values():
        assert pair["lru"]["skipped"] == 4096 and pair["slru"]["skipped"] == 8192
    data["trials"][-1]["rows"][-1]["skipped"] = 2048
    with pytest.raises(ValueError, match="skipped work"):
        summarize(data, reference)


@pytest.mark.parametrize("field,value,error", [
    ("audit_sha256", "wrong", "bit audit"),
    ("pinned_pages", 0, "physical charge"),
    ("prefix_hot_bytes", 2**32, "physical charge"),
])
def test_reject_archive_drift(monkeypatch: pytest.MonkeyPatch, field: str, value: Any, error: str) -> None:
    monkeypatch.syspath_prepend(str(ROOT))
    from report_m13_policy import summarize

    data = read("policies.json")
    data["trials"][0]["rows"][0][field] = value
    with pytest.raises(ValueError, match=error):
        summarize(data, read("controls.json"))


def test_hot_two_slot_fork_matches_original() -> None:
    fork = read("policy-fork.json")
    original = read("fork.json")
    assert fork["shared"] and fork["policy"] == "slru" and fork["checkpoint_tokens"] == 4096
    assert fork["info"] == original["info"] and fork["forks"] == original["forks"]
    before = fork["snapshots"]["before_clear"]
    assert before["prefix_promotions"] == before["prefix_hot_hits"] == 1
    assert before["saved_active_pages"] == 128
    assert not fork["snapshots"]["after_clear"]["prefix_hot_bytes"]
    assert fork["stats"]["paired_steps"] == 501
    assert fork["stats"]["free_pages"] == fork["stats"]["total_pages"]
