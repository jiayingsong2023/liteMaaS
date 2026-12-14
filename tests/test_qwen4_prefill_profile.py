"""Checks for the full Prefill profiler, independent of a resident checkpoint."""

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def profile(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import profile_qwen4_breakdown

    return profile_qwen4_breakdown


def test_exclusive_timeline_does_not_count_parent_twice(profile: ModuleType) -> None:
    class Stamp:
        def __init__(self, value: int) -> None:
            self.value = value

        def elapsed_time(self, end: "Stamp") -> float:
            return float(end.value - self.value)

    trace = profile.Timeline()
    trace.events = [
        (0, "model.other", Stamp(0)), (0, "qsa.mask", Stamp(1)), (0, "qsa.topk", Stamp(3)),
        (0, "qsa.expand", Stamp(9)), (0, "residual.attention", Stamp(10)), (0, "", Stamp(11)),
        (1, "hc.norm_cast_scale", Stamp(14)), (1, "hc.norm_fp32", Stamp(15)),
        (1, "hc.norm_cast_scale", Stamp(18)), (1, "", Stamp(20)),
    ]
    report = trace.summary([2048, 1533])
    assert report["stream_ms"] == 17
    assert report["groups_ms"] == {"model": 1, "qsa": 9, "residual": 1, "hc": 6}
    assert report["chunks_ms"][1] == {"hc.norm_cast_scale": 3, "hc.norm_fp32": 3}
    assert report["exclusive_ms"]["qsa.topk"] == 6


def test_snapshot_rejects_bit_changes_and_unordered_indices(profile: ModuleType) -> None:
    logits = torch.zeros(1, 4)
    state = torch.ones(1, 2, 4, dtype=torch.bfloat16)
    cache = SimpleNamespace(layers=[SimpleNamespace(recurrent_states=[state])])
    expected = profile.snapshot(logits, cache)
    expected["prefill_qsa"] = {"calls": 1, "sha256": "abc"}
    profile.check_audit(profile.snapshot(logits, cache), expected)
    logits[0, 2] = -0.0
    with pytest.raises(RuntimeError, match="first_logits"):
        profile.check_audit(profile.snapshot(logits, cache), expected)
    logits.zero_()
    state.view(torch.int16)[0, 1, 0] += 1
    with pytest.raises(RuntimeError, match="cache"):
        profile.check_audit(profile.snapshot(logits, cache), expected)
    with pytest.raises(RuntimeError, match="prefill_qsa"):
        profile.check_audit(dict(expected, prefill_qsa={"calls": 1, "sha256": "cba"}), expected, indices=True)


def test_profile_validates_32k_coverage_and_final_mixer(profile: ModuleType) -> None:
    lengths = [2048] * 15 + [1533]
    counts = {
        "model.other": 16, "model.layer_other": 640, "moe.other": 640, "gdn": 480,
        "hc.other": 1296, "hc.norm_fp32": 1296, "hc.mix_sigmoid": 1296, "hc.inject_projection": 1280,
        "qsa.split": 630, "qsa.merge": 630,
    }
    for key in ("other", "qkv", "kv_append", "index_prepare", "scores", "mask", "topk", "search", "output"):
        counts["qsa." + key] = 160
    profile.check_counts(counts, lengths)
    fused = dict(counts)
    fused["hc.norm_fused"] = fused.pop("hc.norm_fp32")
    fused["hc.mix_fused"] = fused.pop("hc.mix_sigmoid")
    profile.check_counts(fused, lengths)
    with pytest.raises(RuntimeError, match="normalization"):
        profile.check_counts({**counts, "hc.norm_fused": 1}, lengths)
    with pytest.raises(RuntimeError, match="mixing"):
        profile.check_counts({**counts, "hc.mix_fused": 1}, lengths)
    for key in ("hc.other", "qsa.merge", "qsa.search", "gdn"):
        with pytest.raises(RuntimeError, match=key):
            profile.check_counts({**counts, key: counts[key] - 1}, lengths)


@pytest.mark.parametrize("length", [0, 1, 2049, 32769])
def test_profiler_rejects_invalid_lengths_before_gpu_use(profile: ModuleType, length: int) -> None:
    with pytest.raises(ValueError, match="multi-token"):
        profile.profile_prefill(None, [1] * length, {}, 1, None)
