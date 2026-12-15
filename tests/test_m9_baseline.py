"""CPU coverage of per-request M9 audit isolation and archived workloads."""

from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch


@pytest.fixture
def baseline(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import m9_baseline

    return m9_baseline


@pytest.mark.parametrize("context", (4096, 32768))
def test_m9_reproduces_prompt(context: int, baseline: ModuleType) -> None:
    archive = Path(baseline.__file__).parent / "results/2026-12-14/qwen4-hc-flow" / baseline.ARCHIVES[context]
    saved = json.loads(archive.read_text())
    prompt = baseline.make_prompt(baseline.LENGTHS[context])
    assert sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest() == saved["prompt_sha256_json"]
    with pytest.raises(ValueError):
        baseline.make_prompt(0)


def test_interleaved_audit_isolation(baseline: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(baseline.SparseQSAGraph, "select", lambda t: t)
    monkeypatch.setattr(baseline.SegmentedDecode, "step", lambda t: t)
    monkeypatch.setattr(baseline.qwen4_qsa, "indexed_prefill_attention", lambda q, k, v, ix: ix)
    a, b = baseline.Audit(), baseline.Audit()
    cache = SimpleNamespace(layers=[SimpleNamespace(keys=torch.tensor([0.0]))])
    for index, audit in ((1, a), (2, b)):
        indices = torch.tensor([index])
        with audit.capture():
            baseline.qwen4_qsa.indexed_prefill_attention(indices, indices, indices, indices)
            audit.prefill(indices, cache)
        cache.layers[0].keys.neg_()
    with pytest.raises(RuntimeError, match="multiple final Prefill"):
        b.prefill(torch.zeros(1), cache)

    for index, audit in ((2, b), (1, a), (3, b), (4, a)):
        with audit.capture():
            baseline.SparseQSAGraph.select(torch.tensor([index]))
            baseline.SegmentedDecode.step(torch.tensor([[[index]]]))
    report = a.report([1, 1, 4])
    assert report["cache"] != b.report([2, 2, 3])["cache"]
    assert report["prefill_qsa"] == {"calls": 1, "sha256": sha256(torch.tensor([1]).numpy().tobytes()).hexdigest()}
    digest = sha256(torch.tensor([1, 4]).numpy().tobytes()).hexdigest()
    assert report["decode_qsa"] == {"calls": 2, "sha256": digest}
    assert report["decode_logits"] == {"rows": 2, "sha256": digest}
    baseline.check(report, json.loads(json.dumps(report)))
    for key in report:
        with pytest.raises(RuntimeError, match=key):
            baseline.check(report, {**report, key: None})


def test_loader_requires_bound_experts(baseline: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import nullcontext
    from mini_pd_engine import qwen4_weight_ipc

    args = SimpleNamespace(model=None, config=None, context_tokens=4096)
    shared = torch.ones((1, 1), dtype=torch.uint8)
    model = SimpleNamespace(experts=SimpleNamespace(slab=shared.clone()))
    pipe = SimpleNamespace(recv_bytes=lambda _: b"descriptor")
    monkeypatch.setattr(baseline, "open_qwen4_gguf", lambda _: nullcontext(None))
    monkeypatch.setattr(qwen4_weight_ipc, "import_experts", lambda *args: shared)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(baseline.qwen4, "configure_qwen4_blas", lambda device, policy: policy)
    monkeypatch.setattr(baseline.qwen4, "load_reference", lambda *args, **kwargs: model)
    with baseline.load_model(args) as loaded:
        assert loaded is model
    with pytest.raises(RuntimeError, match="not bound"), baseline.load_model(args, expert_pipe=pipe):
        pass
    model.experts.slab = shared
    with baseline.load_model(args, expert_pipe=pipe) as imported:
        assert imported.experts.slab.data_ptr() == shared.data_ptr()


def test_wrong_length_rejected_before_model_loading(baseline: ModuleType) -> None:
    with pytest.raises(ValueError, match="output length"):
        baseline.run(SimpleNamespace(context_tokens=4096, output_tokens=513))


def test_benchmark_rejects_bad_baseline_and_live_state(
    tmp_path: Path, baseline: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import run_m9

    args = SimpleNamespace(baselines=tmp_path)
    record = dict(context_tokens=4096, prefill_chunk_tokens=2048, prompt_tokens=3583, output_tokens=512,
                  audit={"first_logits": "ref"})
    target = tmp_path / "baseline-4096.json"
    target.write_text(json.dumps(record))
    assert run_m9.expected(args, 4096) == record["audit"]
    target.write_text(json.dumps({**record, "output_tokens": 1}))
    with pytest.raises(ValueError, match="dimensions"):
        run_m9.expected(args, 4096)
    with pytest.raises(RuntimeError, match="drain"):
        run_m9.drained(SimpleNamespace(next_request="2", stats=lambda: {"active": 1}))
    with pytest.raises(TimeoutError):
        run_m9._read(SimpleNamespace(poll=lambda _: False))


def test_benchmark_interleaves_and_checks_tokens(baseline: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
    import run_m9
    from mini_pd_engine.qwen4_runtime import Event

    class Engine:
        def __init__(self) -> None:
            self.index = 0

        def stats(self) -> dict[str, int]:
            return dict(active=0, active_handles=0, occupied_slots=0, reserved_tokens=0,
                        switches=max(0, self.index - 1), switch_dispatch_ns=self.index)

        def submit(self, *args: object, **kwargs: object) -> None:
            pass

        @property
        def next_request(self) -> str | None:
            return "AB"[self.index % 2] if self.index < 1024 else None

        def advance(self) -> Event:
            name = self.next_request
            assert name is not None
            index = self.index // 2
            self.index += 1
            return Event(name, "id", index, 4, "length" if index == 511 else None)

    cases = {name: {"output_ids": [4] * 512} for name in "AB"}
    prompts = {"A": [1], "B": [2]}
    assert run_m9.local(Engine(), cases, prompts, False)["switches"] == 1023
    cases["A"]["output_ids"][100] = 2
    with pytest.raises(RuntimeError, match="wrong output"):
        run_m9.local(Engine(), cases, prompts, False)


def test_single_request_regression_keeps_order_and_rejects_drift(
    baseline: ModuleType, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import run_m9

    args = SimpleNamespace(context_tokens=4096, pairs=2)
    monkeypatch.setattr(run_m9, "expected", lambda *_: {"output_ids": [1] * 512})
    monkeypatch.setattr(run_m9, "Qwen4Runtime", lambda *_, **kw: None)
    monkeypatch.setattr(run_m9, "local", lambda *_: {"A": {"ttft_ms": 1.0, "decode_tok_s": 2.0}})
    reference = {"token_ns": [10, 20], "output_ids": [1] * 512}
    monkeypatch.setattr(run_m9, "generate", lambda *_, **kw: reference)
    rows = run_m9.regression(args, None)
    assert [row["mode"] for row in rows[2:]] == ["generate", "shared", "shared", "generate"]
    reference["output_ids"][12] = 2
    with pytest.raises(RuntimeError, match="generator changed"):
        run_m9.regression(args, None)


def test_m12_ab_order_and_dispatch_gate(
    baseline: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext
    import sys
    from typing import Any
    import run_m12

    config = tmp_path / "config"
    config.write_text("{}")
    target = tmp_path / "ab.json"
    monkeypatch.setattr(sys, "argv", ["run_m12", "--model", "fake", "--config", str(config),
                                     "--output", str(target), "--pairs", "2"])
    model = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=40)))
    monkeypatch.setattr(run_m12, "load_model", lambda _: nullcontext(model))
    monkeypatch.setattr(run_m12, "Qwen4Runtime", lambda *a, **kw: SimpleNamespace(stats=lambda: {"prefill_yields": 0}))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "fake")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    bad = False

    def fake(runtime: Any, *args: Any, trace: dict[str, Any] | None, **kwargs: Any) -> tuple[dict[str, Any], None]:
        if trace is not None:
            trace.update(tokens_ns={"a": [2, 8], "b": [7, 9]}, prefill=[["b", 0, 0, 40, 3, 7]])
        yields = 135 if runtime.prefill_slice_layers else 0
        return dict(stats={"prefill_yields": yields}, paired_steps=481-yields-int(bad)), None

    monkeypatch.setattr(run_m12, "trial", fake)
    run_m12.main()
    rows = json.loads(target.read_text())["rows"]
    assert [row["layers"] for row in rows] == [4, 0, 0, 4, 4, 0]
    assert ["trace" in row for row in rows] == [False]*2 + [True]*4
    bad = True
    with pytest.raises(RuntimeError, match="incorrect Prefill path"):
        run_m12.main()
