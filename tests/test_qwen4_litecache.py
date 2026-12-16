"""M13 prefix identity, isolation and bit-audit gates."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mini_pd_engine.qwen4_litecache import CHUNK, LiteCache, prefix_keys
from mini_pd_engine.qwen4_runtime import Qwen4Runtime


def test_chain_includes_parent_tenant_and_revision() -> None:
    ids = (1,) * CHUNK
    key = prefix_keys("t", ids, "r")
    assert prefix_keys("t", ids[:-1], "r") == ()
    assert prefix_keys("t", ids + (7,), "r") == key
    assert len({key, prefix_keys("u", ids, "r"), prefix_keys("t", ids, "v")}) == 3
    assert prefix_keys("t", ids * 2, "r")[1] != prefix_keys("t", (2,) * CHUNK + ids, "r")[1]
    for size, revision in ((0, "v"), (-1, "v"), (10, "")):
        with pytest.raises(ValueError):
            LiteCache(size, revision)


def test_audit_compares_only_executed_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_m13 import compare
    ref = dict(cache=dict.fromkeys(range(132)), prefill_qsa=list(range(20)),
               decode_logits={"rows": 1}, output_ids=[1, 2])
    match = dict(ref, prefill_qsa=list(range(10, 20)))
    compare(match, ref, CHUNK)
    with pytest.raises(RuntimeError, match="prefill_qsa"):
        compare(dict(match, prefill_qsa=list(reversed(range(10, 20)))), ref, CHUNK)
    with pytest.raises(RuntimeError, match="output_ids"):
        compare(dict(match, output_ids=[1, 3]), ref, CHUNK)


class Tiny:
    def __init__(self) -> None:
        module = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
        self.config = module.Qwen4MoeTextConfig(
            num_hidden_layers=2, layer_types=["linear_attention", "indexed_attention"],
            ple_layer_ids=[1], eos_token_id=9, num_key_value_heads=1, head_dim=8,
            vocab_size=16, indexer_compress_ratio=4,
        )
        self.calls: list[int] = []

    def __call__(self, input_ids: torch.Tensor, cache: Any, **kwargs: Any) -> Any:
        length = input_ids.numel()
        self.calls.append(length)
        gdn, qsa = cache.layers
        keys = input_ids[:, None, :, None].expand(-1, 1, -1, 8).bfloat16()
        qsa.append_paged(keys, -keys)
        qsa.update_compressed_states(keys[:, 0, ::4], None, length, 4, tail=keys[:, 0, -4:])
        gdn.cumulative_length_linear.add_(length)
        for i in range(3):
            gdn.conv_states[i] = input_ids[:, -1:].clone()
        gdn.recurrent_states[0] = input_ids[:, -1:].float()
        logits = torch.zeros(1, 1, 16)
        logits[..., input_ids[0, -1]] = 1
        return SimpleNamespace(cache=cache, logits=logits)


def engine(cap: int = 2 << 20, **kwargs: Any) -> Qwen4Runtime:
    model = SimpleNamespace(weights=SimpleNamespace(device=torch.device("cpu"), dtype=torch.bfloat16),
                            model=Tiny(), qsa_decode="indexed", eos=frozenset({9}), segments=None,
                            sparse_segments=None, short_segments=None, supports_verification=False)
    return Qwen4Runtime(model, context_tokens=4098, paged=True, litecache_bytes=cap,
                        litecache_revision="test", **kwargs)


def emit(rt: Qwen4Runtime, ids: list[int], tenant: str = "a") -> int:
    rt.submit("q", ids, 1, tenant=tenant)
    while rt.next_request:
        event = rt.advance()
        if event:
            assert event.token_index == 0 and event.finish_reason and event.token_id is not None
            return event.token_id
    raise AssertionError("missing token")


def test_exact_partial_longest_and_cross_tenant() -> None:
    rt = engine()
    calls = rt.model.model.calls
    p = [3] * CHUNK
    with pytest.raises(ValueError):
        rt.submit("x", [], 1, tenant="a")
    with pytest.raises(ValueError):
        rt.submit("x", p * 2, 3, tenant="a")
    assert emit(rt, p * 2) == 3 and calls == [CHUNK, CHUNK]
    assert emit(rt, p * 2 + [5]) == 5 and calls[-1] == 1
    assert emit(rt, p + [7]) == 7
    assert emit(rt, p) == 3
    assert emit(rt, p[:-1]) == 3
    assert emit(rt, p, "b") == 3
    assert calls == [CHUNK, CHUNK, 1, 1, CHUNK-1, CHUNK]
    stats = rt.stats()
    assert stats["prefix_skipped_tokens"] == 4 * CHUNK and stats["prefix_hits"] == 3
    assert stats["prefix_entries"] == 3 and stats["prefill_chunks"] == len(calls)
    rt.clear_litecache()
    assert not rt.stats()["prefix_bytes"] and emit(rt, p) == 3 and len(calls) == 7
    with pytest.raises(ValueError, match="2048"):
        engine(chunk_tokens=512)


@pytest.mark.parametrize("damage", ["metadata", "payload", "version", "identity"])
def test_bad_snapshot_recomputes_before_allocating(damage: str) -> None:
    rt = engine()
    p = [3] * CHUNK
    emit(rt, p)
    cache = rt.prefill.prefixes
    assert cache is not None
    key, entry = next(iter(cache._entries.items()))
    if damage == "metadata":
        cache._entries[key] = replace(entry, metadata=b"!" + entry.metadata[1:])
    elif damage == "payload":
        with torch.inference_mode():
            entry.payload[-1] ^= 1
    elif damage == "version":
        cache._entries[key] = replace(entry, version=0)
    else:
        cache._entries[prefix_keys("b", tuple(p), "test")[0]] = cache._entries.pop(key)
    assert emit(rt, p, "b" if damage == "identity" else "a") == 3
    assert cache.invalid == 1 and cache.hits == 0 and cache.used == entry.size
    assert rt.stats()["prefill_chunks"] == 2 and not rt.stats()["assigned_pages"]


def test_cancel_one_restored_request_and_clear_while_other_is_live() -> None:
    rt = engine(decode_burst=1)
    p = [3] * CHUNK
    emit(rt, p)
    first = rt.submit("a", p, 6, tenant="a")
    rt.submit("b", p, 3, tenant="a")
    assert [rt.advance().token_index for _ in range(3)] == [0, 1, 0]
    a, b = rt._requests["a"], rt._requests["b"]
    assert a.lease and b.lease and not set(a.lease.pages).intersection(b.lease.pages)
    assert a.restored_tokens == b.restored_tokens == CHUNK
    with torch.inference_mode():
        a.cache.layers[0].conv_states[2].zero_()
        a.cache.layers[0].recurrent_states[0].zero_()
        a.cache.layers[1].compressed_states["indexer"].zero_()
    assert rt.cancel("a", first)
    rt.clear_litecache()
    assert b.cache.layers[0].conv_states[2].eq(3).all()
    assert b.cache.layers[0].recurrent_states[0].eq(3).all()
    assert b.cache.layers[1].compressed_states["indexer"].eq(3).all()
    assert [rt.advance().token_index for _ in range(2)] == [1, 2]
    assert not rt.stats()["active_handles"] and not rt.stats()["assigned_pages"]


def test_eos_policy_independent_and_budget() -> None:
    p = [9] * CHUNK
    tiny = engine(1)
    assert emit(tiny, p) == 9 and tiny.stats()["prefix_rejected"] == 1
    assert tiny.stats()["prefix_bytes"] == 0
    rt = engine()
    emit(rt, p)
    cap = rt.stats()["prefix_bytes"]
    rt = engine(cap)
    for ignore in (False, True):
        rt.submit("q", p, 2, tenant="a", ignore_eos=ignore)
        first = rt.advance()
        assert first and first.token_id == 9 and first.token_index == 0
        if ignore:
            assert not first.finish_reason and rt.advance().finish_reason == "length"
        else:
            assert first.finish_reason == "stop"
    assert rt.stats()["prefix_hits"] == 1
    assert emit(rt, [5] * CHUNK) == 5 and rt.stats()["prefix_evictions"] == 1
    assert emit(rt, p) == 9 and rt.stats()["prefix_evictions"] == 2
    assert rt.stats()["prefix_peak_bytes"] <= cap


def test_uncommitted_or_inconsistent_layers_cannot_publish() -> None:
    rt = engine()
    attempt = rt.submit("q", [3] * (CHUNK + 1), 1, tenant="a")
    assert rt.advance() is None
    rt.clear_litecache()
    cache = rt.prefill.prefixes
    state = rt._requests["q"]
    lease = state.lease
    assert lease is not None and cache is not None
    with torch.inference_mode():
        for failure in ("partial", "count", "ple"):
            lease.partial_start = 0 if failure == "partial" else None
            state.cache.layers[0].cumulative_length_linear.fill_(CHUNK - int(failure == "count"))
            if failure == "ple":
                state.cache.layers[0].conv_states[2] = None
            cache.publish(state.prefix_path[0], lease, state.cache, torch.zeros(1, 1, 16), rt.model.model.config)
    assert cache.rejected == 3 and not cache.used
    assert rt.cancel("q", attempt) and not rt.stats()["assigned_pages"]


def test_archived_gpu_audits_match_independent_process() -> None:
    from hashlib import sha256
    import json

    root = Path(__file__).resolve().parents[1] / "benchmarks/results/2026-12-16/m13"
    controls = json.loads((root / "controls.json").read_text())
    copy = json.loads((root / "copy.json").read_text())
    fork = json.loads((root / "fork.json").read_text())
    assert controls["info"] == copy["info"] == fork["info"]
    expected = controls["controls"]
    for row in copy["rows"] + fork["warm"]:
        assert row["total_pages"] == row["free_pages"]
        ref = dict(expected[row["case"]])
        assert len(ref["output_ids"]) == row["outputs"]
        tokens = controls["info"]["prompts"][row["case"]][0]
        assert row["chunks"] == (tokens - row["skipped"] + CHUNK - 1) // CHUNK
        if row["audited"]:
            ref["prefill_qsa"] = ref["prefill_qsa"][10 * (row["skipped"] // CHUNK):]
            assert len(ref["prefill_qsa"]) == row["executed_indices"]
            assert sha256(json.dumps(ref, sort_keys=True).encode()).hexdigest() == row["audit_sha256"]
    for key in ("a", "b"):
        ref = expected[key]
        assert len(ref["cache"]) == 132 and ref["decode_logits"]["rows"] == 511
        assert ref["decode_qsa"]["calls"] == 5110
        assert fork["forks"][key] == dict(ref, prefill_qsa=ref["prefill_qsa"][10:])
    assert fork["stats"]["prefix_skipped_tokens"] == 4096 and fork["stats"]["paired_steps"]
    assert copy["stats"]["prefix_evictions"] and copy["stats"]["prefix_peak_bytes"] <= 2 << 30
    for item in (copy, fork):
        assert not any(item["stats"][k] for k in ("prefix_bytes", "active_handles", "reserved_pages"))
