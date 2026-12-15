"""Offline replay and fail-closed checks for the M12 multi-stream benchmark."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import torch

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
ARCHIVE = BENCH / "results/2026-12-15/m12/multi"


@pytest.fixture(autouse=True)
def benchmarks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(BENCH))


def test_ready_order_and_common_window() -> None:
    from report_m12_multi import overlap, rotation

    events = {"a": [1, 2, 4, 6, 8], "b": [3, 5, 7, 9]}
    assert rotation(events, 2) == 1
    assert overlap(events, 3, 8)["counts"] == {"a": 3, "b": 2}
    assert overlap(events, 3, 7)["jain"] == 1
    with pytest.raises(ValueError, match="rotation"):
        rotation({"a": [1, 3, 4], "b": [2, 5, 6]}, 2)
    with pytest.raises(ValueError, match="simultaneous"):
        rotation({"a": [1, 3], "b": [1, 5]}, 2)
    with pytest.raises(ValueError, match="too many"):
        rotation(events, 1)
    with pytest.raises(ValueError, match="unserved"):
        overlap(events, 3, 4)
    with pytest.raises(ValueError, match="common"):
        overlap(events, 1, 8)


@pytest.mark.parametrize("n", (4, 8))
def test_replay_archives(n: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import report_m12_multi as replay

    controls = ARCHIVE / "controls.json"
    source = ARCHIVE / f"slots-{n}.json"
    data = json.loads(source.read_text())
    (tmp_path / source.name).write_bytes(source.read_bytes())
    (tmp_path / controls.name).write_bytes(controls.read_bytes())
    monkeypatch.setattr(sys, "argv", ["report", str(tmp_path), "--slots", str(n)])
    replay.main()
    name = f"report-{n}.json"
    output = json.loads((tmp_path / name).read_text())
    assert output == json.loads((ARCHIVE / name).read_text())
    assert output["mixed"]["max_intervening_decodes"] == n-1
    assert output["sustained"]["intervals"] == n*4*127
    counts = output["mixed"]["while_long_prefills"]["counts"].values()
    assert max(counts)-min(counts) <= 1
    for wave in output["sustained"]["waves"]:
        counts = wave["window"]["counts"].values()
        assert max(counts)-min(counts) <= 1
    with pytest.raises(ValueError, match="digest"):
        replay.report(data, source)
    row = data["rows"][-1]
    row["stats"]["waiting"] = 1
    with pytest.raises(ValueError, match="drain"):
        replay.report(data, controls)
    row["stats"]["waiting"] = 0
    row["tokens_ns"]["0.0"].pop()
    with pytest.raises(ValueError, match="incomplete trace"):
        replay.report(data, controls)


def test_runner_cpu_and_corrupted_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    import run_m12_multi as multi
    from run_m11 import trial

    class FakeModel:
        config = cfg.Qwen4MoeTextConfig(num_hidden_layers=2, layer_types=["linear_attention", "indexed_attention"],
                                        ple_layer_ids=[1], eos_token_id=9, num_key_value_heads=2, head_dim=256)

        def __call__(self, input_ids: torch.Tensor, cache: Any, **kwargs: Any) -> Any:
            keys = input_ids[:, None, :, None].expand(-1, 2, -1, 256).bfloat16()
            cache.layers[1].append_paged(keys, -keys)
            return SimpleNamespace(logits=torch.arange(8).view(1, 1, -1), cache=cache)

    model = SimpleNamespace(weights=SimpleNamespace(device=torch.device("cpu"), dtype=torch.bfloat16),
                            model=FakeModel(), qsa_decode="indexed", eos=frozenset(), segments=None,
                            sparse_segments=None, short_segments=None, supports_verification=False)
    runtime = multi.Qwen4Runtime(model, context_tokens=64, max_active=4, max_waiting=4, paged=True)
    monkeypatch.setattr(multi, "make_prompt", lambda n, seed: [seed%8]*3)
    monkeypatch.setattr(multi, "LIMIT", 20)
    for method in ("synchronize", "reset_peak_memory_stats", "memory_allocated", "memory_reserved",
                   "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, method, lambda: 0)
    refs = {}
    for k, recipe in multi.CASES.items():
        _, ref = trial(runtime, {k: multi.make_prompt(*recipe)}, 20, batch=False, audit=True)
        refs.update(ref)
    mixed = multi.run(runtime, refs, mixed=True, waves=1, audit=True)
    assert len(mixed["jobs"]) == 4 and mixed["drained"]["pages"] == 0
    burst = multi.run(runtime, refs, mixed=False, waves=2, audit=False)
    assert len(burst["samples"]) == 24 and burst["drained"]["active"] == 0
    refs["s0"]["output_ids"][-1] = 99
    with pytest.raises(RuntimeError, match="drift"):
        multi.run(runtime, refs, mixed=False, waves=2, audit=False)
    runtime.memory.free[0] = runtime.memory.free[1]
    with pytest.raises(RuntimeError, match="cleanup"):
        multi.verify_drain(runtime)


def test_benchmark_entry_points(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import m12_controls as controls
    import run_m12_multi as multi

    config = tmp_path / "config"
    config.write_text("{}")
    path = tmp_path / "control"
    output = tmp_path / "data"
    base = ["benchmark", "--model", "model", "--config", str(config), "--output"]
    monkeypatch.setattr(sys, "argv", base+[str(path)])
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "cpu")
    for module in (controls, multi):
        monkeypatch.setattr(module, "load_model", lambda _: nullcontext(None))
        monkeypatch.setattr(module, "Qwen4Runtime", lambda *args, **kwargs: None)
    monkeypatch.setattr(controls, "trial", lambda _, prompts, *args, **kwargs: (None, prompts))
    controls.main()
    assert set(json.loads(path.read_text())["controls"]) == set(controls.CASES)
    args = base+[str(output), "--slots", "4", "--controls", str(path)]
    monkeypatch.setattr(sys, "argv", args)
    monkeypatch.setattr(multi, "run", lambda *_a, **kw: dict(jobs=[], drained={}, **kw))
    multi.main()
    assert [r["waves"] for r in json.loads(output.read_text())["rows"]] == [2, 2, 4, 4]
    config.write_text("changed")
    with pytest.raises(RuntimeError, match="environment"):
        multi.main()
    monkeypatch.setattr(sys, "argv", args+["--waves", "1"])
    with pytest.raises(SystemExit):
        multi.main()


def test_replay_wide_joint_order_and_no_common_window() -> None:
    from report_m12_multi import describe, rotation

    stamps = {"b": [1, 3, 4], "a": [2, 3, 4], "long": [5, 6, 7]}
    batches = [[3, ["b", "a"]], [4, ["b", "a"]]]
    assert rotation(stamps, 3, batches) == 1
    with pytest.raises(ValueError, match="rotation"):
        rotation(stamps, 3, [[3, ["a", "b"]], batches[1]])
    with pytest.raises(ValueError, match="invalid joint"):
        rotation(stamps, 3, [[3, ["a", "a"]], batches[1]])
    row = dict(mixed=True, tokens_ns=stamps, batches=batches, prefill=[], elapsed_ns=7,
               submitted_ns={"b": 0, "a": 0, "long": 2}, first_dispatch_ns={"b": 0, "a": 1, "long": 2})
    metrics = describe(row, 3)
    assert metrics["common"] is None
    assert metrics["while_long_prefills"]["counts"] == {"a": 2, "b": 2}


def test_policy_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import run_m12_policy as policy

    path = tmp_path / "result"
    controls = tmp_path / "control"
    controls.write_text('{"controls": {}, "environment": {}}')
    monkeypatch.setattr(sys, "argv", ["policy", "--slots", "8", "--controls", str(controls), "--model", "fake",
                                     "--config", "fake", "--experiment", "endurance", "--output", str(path)])
    monkeypatch.setattr(policy, "metadata", lambda _: {})
    monkeypatch.setattr(policy, "load_model", lambda _: nullcontext(None))
    monkeypatch.setattr(policy, "Qwen4Runtime", lambda *args, **kw: SimpleNamespace())
    monkeypatch.setattr(policy, "run", lambda *args, **kw: dict(elapsed_ns=10**9, yields=1, widths={}, captures=1))
    monkeypatch.setattr(policy, "interrupt", lambda e, c, mode, rng: dict(mode=mode, elapsed_ns=1200*10**9, drained={}))
    policy.main()
    result = json.loads(path.read_text())
    assert result["active_ns"] == 3615*10**9
    assert len(result["rows"]) == 20 and sorted(f["mode"] for f in result["faults"]) == ["cancel", "error", "timeout"]
    assert policy.schedule("round", 1) == [(True, "single"), (True, "round")]
    assert policy.schedule("refill", 2) == [(False, "wide"), (False, "round")]


def test_policy_archive_rejects_missing_audit_or_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import report_m12_policy as policy

    source = ARCHIVE.parent / "policy" / "refill-4.json"
    control = ARCHIVE / "controls.json"
    copy = tmp_path / source.name
    copy.write_bytes(source.read_bytes())
    monkeypatch.setattr(sys, "argv", ["report", "--controls", str(control), str(copy)])
    policy.main()
    assert json.loads(copy.with_suffix(".report.json").read_text()) == json.loads(
        source.with_suffix(".report.json").read_text())
    trace = json.loads(copy.read_text())
    trace["rows"][0]["observed_rows"] -= 1
    with pytest.raises(ValueError, match="audit"):
        policy.policy_report(trace, control)
    trace["rows"][0]["observed_rows"] += 1
    trace["rows"][-1]["batches"].pop()
    with pytest.raises(ValueError, match="incomplete timing"):
        policy.policy_report(trace, control)


@pytest.mark.parametrize("name", ["round-4", "refill-cached-4", "endurance-8"])
def test_policy_replay_and_drain(name: str) -> None:
    from report_m12_policy import policy_report

    source = ARCHIVE.parent / "policy" / f"{name}.json"
    control = ARCHIVE / "controls.json"
    trace = json.loads(source.read_text())
    assert policy_report(trace, control) == json.loads(source.with_suffix(".report.json").read_text())
    if name == "endurance-8":
        trace["faults"][-1]["stats"]["reserved_tokens"] = 1
        with pytest.raises(ValueError, match="not drained"):
            policy_report(trace, control)
    else:
        trace["rows"].pop()
        with pytest.raises(ValueError, match="unmatched arms"):
            policy_report(trace, control)
