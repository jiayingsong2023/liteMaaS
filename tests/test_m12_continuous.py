"""Exercise the closed-loop collector and independently replay its fault and cache ledger."""

import json
from pathlib import Path
from tempfile import TemporaryFile
from types import SimpleNamespace
from typing import Any

import pytest
import torch

BENCH = Path(__file__).resolve().parents[1]/"benchmarks"
ARCHIVE = BENCH/"results/2026-12-15/m12"
ROOT = ARCHIVE/"continuous"
BASE = ARCHIVE/"multi/controls.json"
EXTRA = ARCHIVE/"arrival/extra.json"
TAIL = BENCH/"results/2026-12-16/m12"


@pytest.fixture(autouse=True)
def imports(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(BENCH))


def test_cold_ple_is_private_and_restores_owner(tmp_path: Path) -> None:
    from hashlib import sha256
    from run_m12_cold_ple import PLE, cold_table, copy_table
    from mini_pd_engine.gguf import GGUFShard

    payload = bytes(range(144))
    original = object.__new__(GGUFShard)
    original.header = SimpleNamespace(data_offset=32)
    original.tensors = {PLE: SimpleNamespace(offset=64, nbytes=len(payload), row_bytes=72)}
    original._mapping = bytes(96)+payload
    checkpoint = SimpleNamespace(_owners={PLE: original})
    with TemporaryFile(dir=tmp_path) as private:
        assert copy_table(checkpoint, private) == sha256(payload).hexdigest()
        with pytest.raises(RuntimeError, match="interrupted"), cold_table(checkpoint, private):
            assert checkpoint._owners[PLE] is not original
            with checkpoint._owners[PLE].tensor_rows(PLE, 1, 1) as data:
                assert data.readonly and bytes(data) == payload[72:]
            raise RuntimeError("interrupted")
        assert checkpoint._owners[PLE] is original
    with (tmp_path/"named").open("wb+") as named, pytest.raises(ValueError, match="unlinked"):
        with cold_table(checkpoint, named):
            pytest.fail("may only evict the private copy")


@pytest.mark.parametrize("hour_workload", [False, True])
def test_continuous_cpu(monkeypatch: pytest.MonkeyPatch, hour_workload: bool) -> None:
    cfg = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    import run_m12_continuous as runner
    from report_m12_continuous import replay
    from mini_pd_engine.qwen4_runtime import Qwen4Runtime, RequestState

    class Model:
        config = cfg.Qwen4MoeTextConfig(num_hidden_layers=2, layer_types=["linear_attention", "indexed_attention"],
                                        ple_layer_ids=[1], eos_token_id=9, num_key_value_heads=1, head_dim=8)

        def __call__(self, input_ids: torch.Tensor, cache: Any, **kwargs: Any) -> Any:
            keys = input_ids[:, None, :, None].expand(-1, 1, -1, 8).bfloat16()
            cache.layers[1].append_paged(keys, -keys)
            return SimpleNamespace(logits=torch.arange(8).view(1, 1, -1), cache=cache)

    model = SimpleNamespace(weights=SimpleNamespace(device=torch.device("cpu"), dtype=torch.bfloat16),
                            model=Model(), qsa_decode="indexed", eos=frozenset(), segments=None,
                            sparse_segments=None, short_segments=None, supports_verification=False)
    engine = Qwen4Runtime(model, context_tokens=8192 if hour_workload else 64, max_active=8, max_waiting=8, paged=True,
                          adaptive_decode=True, prefill_slice_layers=4, slice_round=True, chunk_round=True)
    for method in ("synchronize", "reset_peak_memory_stats", "memory_allocated", "memory_reserved",
                   "max_memory_allocated", "max_memory_reserved"):
        monkeypatch.setattr(torch.cuda, method, lambda: 0)

    def create(batch: Any, states: list[RequestState]) -> None:
        batch.graphs = {}

    def step(batch: Any, states: list[RequestState], ids: torch.Tensor) -> torch.Tensor:
        return torch.cat([model.model(ids[i:i+1], s.cache).logits for i, s in enumerate(states)])

    monkeypatch.setattr(runner.BatchedDecode, "__init__", create)
    monkeypatch.setattr(runner.BatchedDecode, "matches", lambda self, states: True)
    monkeypatch.setattr(runner.BatchedDecode, "step", step)
    jobs = 64
    if hour_workload:
        # Replay the archived request mix and fault seed with synthetic logits.
        # Model each sliced chunk as ten four-layer turns, retaining actual
        # ownership, queueing, chunk length, page growth and retirement logic.
        jobs = json.loads((ROOT/"hour.report.json").read_bytes())["requests"]
        advance = engine.prefill.advance

        def sliced(state: RequestState, *, layer_budget: int) -> int | None:
            if layer_budget:
                state.options["turns"] = state.options.get("turns", 0)+1
                if state.options["turns"] < 10:
                    state.partial = SimpleNamespace()
                    return None
            state.options.clear()
            state.partial = None
            return advance(state)

        monkeypatch.setattr(engine.prefill, "advance", sliced)
        monkeypatch.setattr(engine.decode, "can_batch", lambda states: all(len(s.prompt) > 2048 for s in states))
    else:
        monkeypatch.setattr(engine.decode, "can_batch", lambda states: all(s.prompt[0] != 1 for s in states))
        monkeypatch.setattr(runner, "recipe", lambda name: ([1 if name == "chat" else 2], 24))
    refs = {name: {"output_ids": [7]*runner.recipe(name)[1]} for name in set(runner.workload(1215))}
    row = runner.run(engine, refs, jobs=jobs, seconds=0, audit=False, faults=True, seed=1215)
    result = replay(row, refs)
    assert result["failures"] and result["completed"] < jobs
    assert result["multiple_prefill_turns"] == 0
    assert set(result["outcomes"]) == {"length", "cancel", "timeout", "error"}
    assert result["drained"]["pages"] == 0


@pytest.mark.parametrize("name", ["lru-audit", "reuse-audit", "fault-audit"])
def test_replay_audits(name: str) -> None:
    from report_m12_continuous import report

    path = ROOT/f"{name}.json"
    data = report(path, BASE, EXTRA)
    assert data == json.loads(path.with_suffix(".report.json").read_text())
    assert data["audited"] == data["completed"]
    assert data["max_intervening_decodes"] < 8
    if name == "fault-audit":
        assert data["failures"] and data["invalidated"]
        assert data["outcomes"]["cancel"] and data["outcomes"]["timeout"]
    else:
        assert data["unique_groups"] > 24 and data["evictions"]
        assert data["recaptures"] and data["hits_after_recapture"]
        assert bool(data["warmup_reuses"]) == (name == "reuse-audit")


def test_matched_timed_runs() -> None:
    from report_m12_continuous import compare

    data = compare(ROOT, BASE, EXTRA)
    assert data == json.loads((ROOT/"comparison.json").read_bytes())
    assert len(data["trials"]["reuse"]) == len(data["trials"]["lru"]) == 3


def test_ple_pairs_and_replacement_order() -> None:
    from report_m12_continuous import compare, report

    for name in ("round-audit", "hint-audit", "hint-fault"):
        path = TAIL/f"{name}.json"
        data = report(path, BASE, EXTRA)
        assert data == json.loads(path.with_suffix(".report.json").read_bytes())
        assert data["audited"] == data["completed"]
        assert data["max_prefill_turns"] == 1 and data["max_intervening_decodes"] <= 7
        if name == "hint-fault":
            assert data["failures"] and data["outcomes"]["cancel"] and data["outcomes"]["timeout"]
        else:
            assert data["ple"]["calls"] > 0
    assert compare(TAIL, BASE, EXTRA, ple=True) == json.loads((TAIL/"comparison.json").read_bytes())


def test_bad_ple_trace() -> None:
    from report_m12_continuous import replay

    refs = json.loads(BASE.read_bytes())["controls"] | json.loads(EXTRA.read_bytes())["controls"]
    row = json.loads((TAIL/"round-audit.json").read_bytes())
    row["ple_gathers"][0]["wall_ns"] = row["elapsed_ns"]
    with pytest.raises(ValueError, match="PLE measurement"):
        replay(row, refs)
    row["ple_gathers"].pop()
    with pytest.raises(ValueError, match="duplicate PLE"):
        replay(row, refs)


def test_private_ple_pairs() -> None:
    from report_m12_continuous import compare

    directory = TAIL/"cold"
    result = compare(directory, BASE, EXTRA, ple=True)
    assert result == json.loads((directory/"comparison.json").read_bytes())
    assert result["private_ple_bytes"] > 0 and len(result["private_ple_sha256"]) == 64


def test_hour_with_repeated_failures() -> None:
    from report_m12_continuous import report

    path = ROOT/"hour.json"
    data = report(path, BASE, EXTRA)
    assert data == json.loads(path.with_suffix(".report.json").read_bytes())
    assert data["saturated_s"] >= 3600
    assert data["failures"] > 1 and data["outcomes"]["cancel"] > 1 and data["outcomes"]["timeout"] > 1
    assert data["max_intervening_decodes"] < 8
    assert data["evictions"] and data["invalidated"] and data["warmup_reuses"]
    assert all(q["samples"] and q["outputs"] for q in data["quarters"])


def test_corrupt_ledger() -> None:
    from report_m12_continuous import replay

    refs = json.loads(BASE.read_bytes())["controls"] | json.loads(EXTRA.read_bytes())["controls"]
    row = json.loads((ROOT/"lru-audit.json").read_bytes())
    row["records"][0][-1] = 7
    with pytest.raises(ValueError, match="saturation"):
        replay(row, refs)
    row["records"][0][-1] = 8
    row["samples"][0]["waiting"] = 7
    with pytest.raises(ValueError, match="pool sample"):
        replay(row, refs)
    row["samples"][0]["waiting"] = 8
    eviction = next(step for step in row["records"] if step[7])
    eviction[7] = 0
    with pytest.raises(ValueError, match="LRU"):
        replay(row, refs)
    eviction[7] = 1
    row["outputs"]["2"] = "invalid"
    with pytest.raises(ValueError, match="output"):
        replay(row, refs)
