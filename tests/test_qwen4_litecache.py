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
            gdn.is_conv_states_initialized[i] = gdn.has_previous_state[i] = True
        gdn.recurrent_states[0] = input_ids[:, -1:].float()
        gdn.is_recurrent_states_initialized[0] = True
        logits = torch.zeros(1, 1, 16)
        logits[..., input_ids[0, -1]] = 1
        return SimpleNamespace(cache=cache, logits=logits)


def engine(cap: int = 2 << 20, *, context: int = 4098, **kwargs: Any) -> Qwen4Runtime:
    model = SimpleNamespace(weights=SimpleNamespace(device=torch.device("cpu"), dtype=torch.bfloat16),
                            model=Tiny(), qsa_decode="indexed", eos=frozenset({9}), segments=None,
                            sparse_segments=None, short_segments=None, supports_verification=False)
    return Qwen4Runtime(model, context_tokens=context, paged=True, litecache_bytes=cap,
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


@pytest.mark.parametrize("shared", [False, True])
def test_restored_slot_preserves_graph_addresses_and_history(shared: bool) -> None:
    from mini_pd_engine.qwen4_graph import RecurrentSegmentGraph, _state_tensors

    rt = engine(litecache_shared_pages=shared)
    emit(rt, [5] * CHUNK)
    cache = rt.memory.caches[0]
    fixed = cache.layers[0]
    addresses = [t.data_ptr() for t in _state_tensors(fixed)]
    with torch.inference_mode():
        fixed.recurrent_states[0].zero_()
        assert emit(rt, [5] * CHUNK) == 5
        assert cache.layers[0] is fixed
        assert [t.data_ptr() for t in _state_tensors(fixed)] == addresses
        assert cache.get_recurrent_state(0).item() == 5
        assert all(fixed.has_previous_state.values())
        # A single-row graph may also bind a different incoming layer before
        # the first joint graph is captured for this physical slot combination.
        from copy import deepcopy
        incoming = deepcopy(fixed)
        fixed.reset()
        cache.layers[0] = incoming
        graph = RecurrentSegmentGraph.__new__(RecurrentSegmentGraph)
        graph.layers = ((0, fixed),)
        graph.bind(cache)
        assert cache.get_recurrent_state(0).item() == 5
        assert all(fixed.has_previous_state.values())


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


def test_shared_forks_cancel_clear_and_independent_state() -> None:
    rt = engine(litecache_shared_pages=True, decode_burst=1)
    p = [3] * CHUNK
    emit(rt, p)
    pool = rt.memory
    assert pool is not None and pool.pinned_pages == 128
    first = rt.submit("a", p, 6, tenant="a")
    rt.submit("b", p, 3, tenant="a")
    assert [rt.advance().token_index for _ in range(3)] == [0, 1, 0]
    a, b = rt._requests["a"], rt._requests["b"]
    assert a.lease and b.lease and a.lease.pages[:128] == b.lease.pages
    common = b.lease.pages[0]
    assert pool.refs[common] == 3 and rt.stats()["saved_active_pages"] == 128
    with torch.inference_mode():
        a.cache.layers[0].conv_states[2].zero_()
        a.cache.layers[0].recurrent_states[0].zero_()
        a.cache.layers[1].compressed_states["indexer"].zero_()
        a.cache.layers[1].compression_tails["indexer"].zero_()
    assert rt.cancel("a", first) and pool.refs[common] == 2
    rt.clear_litecache()
    assert pool.refs[common] == 1 and not pool.pins
    assert b.cache.layers[0].conv_states[2].eq(3).all()
    assert b.cache.layers[0].recurrent_states[0].eq(3).all()
    assert b.cache.layers[1].compressed_states["indexer"].eq(3).all()
    assert b.cache.layers[1].compression_tails["indexer"].eq(3).all()
    assert [rt.advance().token_index for _ in range(2)] == [1, 2]
    assert not any(pool.refs) and not rt.stats()["active_handles"]


def test_nested_checkpoints_charge_unique_pages_and_validate_kv() -> None:
    rt = engine(litecache_shared_pages=True)
    p = [3] * CHUNK
    assert emit(rt, p * 2) == 3
    pool = rt.memory
    assert pool is not None
    stats = rt.stats()
    assert stats["prefix_entries"] == stats["page_pins"] == 2
    assert stats["pinned_pages"] == 256 and sum(pool.pin_refs) == 384
    assert stats["prefix_bytes"] == stats["prefix_packed_bytes"] + 256 * pool.page_bytes
    assert emit(rt, p * 2) == 3 and rt.stats()["prefix_skipped_tokens"] == 4096
    # Corrupt one page exclusive to the longer entry. No partial binding
    # and no fallback to a shorter prefix on integrity failure.
    page = next(i for i, n in enumerate(pool.pin_refs) if n == 1)
    with torch.inference_mode():
        pool.kv[1][:, :, :, page * pool.page_size].zero_()
    assert emit(rt, p * 2) == 3 and rt.stats()["prefix_invalid"] == 1
    assert rt.stats()["prefill_chunks"] == 4
    assert emit(rt, p, "t2") == 3 and rt.stats()["prefix_hits"] == 1
    rt.clear_litecache()
    assert not any(pool.refs) and not any(pool.pin_refs)
    assert sorted(pool.free) == list(range(pool.capacity))


@pytest.mark.parametrize("max_pages", [1, 2])
def test_tail_cow_or_reclaim_sole_pin_before_decode(max_pages: int) -> None:
    rt = engine(litecache_shared_pages=True, page_size=4096, max_active=1,
                token_budget=max_pages * 4096)
    p = [3] * CHUNK
    assert emit(rt, p) == 3
    pool = rt.memory
    assert pool is not None and pool.capacity == max_pages
    pin = next(iter(pool.pins))
    rt.submit("q", p, 2, tenant="a")
    assert rt.advance().token_id == 3 and rt.advance().token_id == 3
    if max_pages == 1:
        assert rt.stats()["prefix_evictions"] == 1 and not pool.pins and pool.cow_pages == 0
    else:
        assert pool.cow_pages == 1 and pool.cow_tokens == CHUNK and pin in pool.pins
        assert emit(rt, p + [5]) == 5 and pool.cow_pages == 2
        assert emit(rt, p) == 3 and rt.stats()["prefix_hits"] == 3
    rt.clear_litecache()
    assert not any(pool.refs) and not rt.stats()["assigned_pages"]


def test_shared_cache_eviction_pressure_and_failed_restore(monkeypatch: pytest.MonkeyPatch) -> None:
    rt = engine(litecache_shared_pages=True, token_budget=CHUNK + 1, max_active=1)
    p = [3] * CHUNK
    assert emit(rt, p) == 3 and emit(rt, p, "other") == 3
    pool = rt.memory
    assert pool is not None and len(pool.pins) == 1 and rt.stats()["prefix_evictions"] == 1

    def fail(*args: Any) -> None:
        raise RuntimeError("fault after shared restore")

    rt.submit("x", p, 1, tenant="other", on_prefill=fail)
    with pytest.raises(RuntimeError, match="after shared"):
        rt.advance()
    assert not pool.active and sum(pool.refs) == pool.pinned_pages == 128
    assert emit(rt, p, "other") == 3
    rt.clear_litecache()
    from mini_pd_engine.qwen4_connector import _Pack

    def oom(*args: Any) -> None:
        raise torch.OutOfMemoryError("injected cache allocation failure")

    monkeypatch.setattr(_Pack, "materialize", oom)
    assert emit(rt, p) == 3 and rt.stats()["prefix_rejected"] == 1
    assert not pool.pins and not any(pool.refs)
    assert not rt.stats()["prefix_bytes"] and len(pool.free) == pool.capacity


def test_three_page_arena_distinguishes_producer_and_fork_cow() -> None:
    rt = engine(litecache_shared_pages=True, page_size=4096, token_budget=8192, decode_burst=1)
    p = [3] * CHUNK
    for tenant in ("a", "b"):
        rt.submit("q", p, 2, tenant=tenant)
        assert [rt.advance().token_id for _ in range(2)] == [3, 3]
    pool = rt.memory
    assert pool is not None and pool.capacity == 3
    assert pool.cow_pages == 2 and pool.pinned_pages == 2 and len(pool.free) == 1
    for key, suffix in (("x", 4), ("y", 5)):
        rt.submit(key, p + [suffix], 4, tenant="a")
    assert [rt.advance().token_id for _ in range(3)] == [4, 4, 5]
    assert pool.cow_pages == 4 and pool.cow_tokens == 4 * CHUNK
    assert rt.stats()["prefix_evictions"] == 1 and pool.pinned_pages == 1 and not pool.free
    pin = next(iter(pool.pins))
    for lease in pool.active.values():
        assert lease.pages != list(pin.pages)
        assert pool.kv[1][0].index_select(2, lease.rows(0, CHUNK)).eq(3).all()
    rt.clear_litecache()
    assert len(pool.free) == 1
    while rt.next_request:
        event = rt.advance()
        assert event and event.token_id == {"x": 4, "y": 5}[event.request_id]
    assert sorted(pool.free) == [0, 1, 2] and not any(pool.refs)


def test_shared_unpack_oom_recomputes_from_empty_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    rt = engine(litecache_shared_pages=True)
    p = [3] * CHUNK
    assert emit(rt, p) == 3

    def oom(*args: Any) -> None:
        raise torch.OutOfMemoryError("injected private clone failure")

    monkeypatch.setattr("mini_pd_engine.qwen4_litecache._isolate_recurrent", oom)
    assert emit(rt, p) == 3
    stats = rt.stats()
    assert stats["prefix_hits"] == 0 and stats["prefix_misses"] == 2
    assert stats["prefill_chunks"] == 2 and stats["prefix_evictions"] == 1
    assert stats["prefix_entries"] == 1 and stats["pinned_pages"] == 128
    rt.clear_litecache()
    assert not rt.stats()["assigned_pages"]


def test_shared_gpu_archives_preserve_reference_and_ownership() -> None:
    import json

    root = Path(__file__).resolve().parents[1] / "benchmarks/results/2026-12-16/m13"
    private = json.loads((root / "fork.json").read_text())
    for file in ("shared-fork.json", "shared-cow.json"):
        data = json.loads((root / file).read_text())
        assert data["shared"] and data["info"] == private["info"] and data["forks"] == private["forks"]
        before = data["snapshots"]["before_clear"]
        after = data["snapshots"]["after_clear"]
        assert after["active_physical_pages"] == before["active_physical_pages"]
        assert after["pinned_pages"] == after["page_pins"] == after["prefix_bytes"] == 0
        if file == "shared-fork.json":
            assert after["saved_active_pages"] == 128 and after["cow_pages"] == 0
            assert after["saved_active_pages"] * after["page_bytes"] == 40 << 20
        else:
            warm = data["snapshots"]["after_warmup"]
            assert after["cow_pages"] - warm["cow_pages"] == 2
            assert after["cow_tokens"] - warm["cow_tokens"] == 4096
            assert after["saved_active_pages"] == 0 and after["prefix_evictions"] == 1
        assert data["stats"]["free_pages"] == data["stats"]["total_pages"]
    shared = json.loads((root / "shared.json").read_text())
    copy = json.loads((root / "copy.json").read_text())
    assert shared["shared"] and shared["info"] == copy["info"]
    for a, b in zip(shared["rows"], copy["rows"], strict=True):
        assert a["free_pages"] + a["pinned_pages"] == a["total_pages"]
        assert a["retained"] == a["packed"] + a["pinned_pages"] * shared["stats"]["page_bytes"]
        for field in ("case", "tenant", "skipped", "chunks", "outputs", "audit_sha256", "mode"):
            assert a.get(field) == b.get(field)
        if a["case"] == "16384":
            assert a["pinned_pages"] == 1024 and a["entries"] == b["entries"] == 8
            assert a["retained"] < b["retained"]
    assert shared["stats"]["free_pages"] == shared["stats"]["total_pages"]
    assert shared["stats"]["prefix_peak_bytes"] <= 2 << 30


def test_policy_validation() -> None:
    for interval in (-CHUNK, 0, 1, 2049, True, 4096.0):
        with pytest.raises(ValueError, match="interval"):
            LiteCache(1024, "t", checkpoint_tokens=interval)
    with pytest.raises(ValueError, match="policy"):
        LiteCache(1024, "t", policy="unknown")


@pytest.mark.parametrize("stride,depths", [(1, [1, 2, 3, 4, 5, 6, 7]), (2, [1, 2, 4, 6, 7]), (4, [1, 4, 7])])
def test_absolute_checkpoint_spacing_after_restore(stride: int, depths: list[int]) -> None:
    rt = engine(context=8 * CHUNK, litecache_shared_pages=True, litecache_checkpoint_tokens=stride * CHUNK)
    p = [3] * CHUNK
    emit(rt, p)
    assert emit(rt, p * 7 + [4]) == 4
    cache = rt.prefill.prefixes
    assert cache is not None
    keys = prefix_keys("a", tuple(p * 7), "test")
    assert list(cache._entries) == [keys[i - 1] for i in depths]
    stats = rt.stats()
    assert stats["prefix_omitted"] == 7 - len(depths)
    assert stats["prefix_recurrent_bytes"] == 4 * len(depths)
    assert stats["pinned_pages"] == 7 * CHUNK // 16
    assert emit(rt, p * 3) == 3
    expected = max(d for d in depths if d <= 3)
    assert rt.stats()["prefix_skipped_tokens"] == (1 + expected) * CHUNK
    assert emit(rt, p * 3) == 3 and rt.stats()["prefix_skipped_tokens"] == (4 + expected) * CHUNK
    rt.clear_litecache()
    assert not rt.stats()["prefix_recurrent_bytes"] and not rt.stats()["pinned_pages"]


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("policy", ["lru", "slru"])
def test_hot_prefix_survives_one_pass_scan(shared: bool, policy: str) -> None:
    p = [2] * CHUNK
    sizing = engine(litecache_shared_pages=shared)
    emit(sizing, p)
    size = sizing.stats()["prefix_bytes"]
    rt = engine(cap=2 * size, litecache_shared_pages=shared, litecache_policy=policy)
    for domain in ("hot", "hot", "cold1", "cold2", "hot"):
        emit(rt, p, domain)
    stats = rt.stats()
    assert stats["prefix_hits"] == (2 if policy == "slru" else 1)
    assert stats["prefix_hot_hits"] == (1 if policy == "slru" else 0)
    assert stats["prefix_byte_evictions"] == (1 if policy == "slru" else 2)
    assert stats["prefix_bytes"] == 2 * size and not stats["prefix_page_evictions"]
    if policy == "slru":
        emit(rt, p, "cold2")
        assert rt.stats()["prefix_demotions"] == 1
        assert rt.stats()["prefix_hot_bytes"] == size
    rt.clear_litecache()
    assert rt.stats()["prefix_hot_bytes"] == rt.stats()["prefix_hot_entries"] == 0


@pytest.mark.parametrize("policy", ["lru", "slru"])
def test_arena_pressure_prefers_a_reclaimable_leaf(policy: str) -> None:
    rt = engine(litecache_shared_pages=True, litecache_policy=policy, max_active=1)
    p = [2] * CHUNK
    emit(rt, p * 2)
    emit(rt, p, "other")
    assert rt.stats()["prefix_page_evictions"] == (1 if policy == "slru" else 2)
    assert not rt.stats()["prefix_byte_evictions"]
    emit(rt, p)
    assert rt.stats()["prefix_skipped_tokens"] == (CHUNK if policy == "slru" else 0)


def test_same_prefix_publication_retains_one_pin_per_checkpoint() -> None:
    rt = engine(litecache_shared_pages=True, litecache_policy="slru", litecache_checkpoint_tokens=8192)
    p = [2] * CHUNK
    for name in ("first", "second"):
        rt.submit(name, p * 2, 1, tenant="local")
    assert rt.advance() is None
    assert rt.advance().request_id == "second"
    assert rt.advance().request_id == "first"
    stats = rt.stats()
    assert stats["prefix_duplicates"] == 1 and stats["prefix_hits"] == 1
    assert stats["prefix_published"] == stats["page_pins"] == 2
    assert stats["prefix_promotions"] == 1 and stats["prefill_chunks"] == 3
    assert stats["pinned_pages"] == 256 and stats["prefix_skipped_tokens"] == CHUNK
    emit(rt, p * 2, "local")
    assert rt.stats()["prefix_hot_bytes"] == rt.stats()["prefix_bytes"]
    rt.clear_litecache()
    assert rt.memory and not any(rt.memory.refs)


def test_corruption_removes_protection_and_keeps_active_lease() -> None:
    rt = engine(litecache_shared_pages=True, litecache_policy="slru", decode_burst=1)
    p = [3] * CHUNK
    emit(rt, p)
    rt.submit("active", p, 5, tenant="a")
    assert rt.advance().token_id == 3
    cache = rt.prefill.prefixes
    assert cache and cache.stats()["prefix_hot_entries"] == 1
    key = prefix_keys("a", tuple(p), "test")[0]
    cache._entries[key] = replace(cache._entries[key], version=0)
    rt.submit("new", p, 1, tenant="a")
    assert rt.advance().request_id == "active"
    assert rt.advance().request_id == "new"
    assert cache.stats()["prefix_hot_entries"] == 0 and cache.invalid == 1
    assert cache.stats()["prefix_recurrent_bytes"] == 4
    rt.clear_litecache()
    while rt.next_request:
        assert rt.advance().token_id == 3
    assert not rt.stats()["assigned_pages"]


def test_protection_cannot_block_a_required_page_allocation() -> None:
    rt = engine(litecache_shared_pages=True, litecache_policy="slru", max_active=1, token_budget=2049)
    p = [3] * CHUNK
    emit(rt, p)
    emit(rt, p)
    assert rt.stats()["prefix_hot_entries"] == 1
    assert emit(rt, [4] * CHUNK) == 4
    stats = rt.stats()
    assert stats["prefix_page_evictions"] == stats["prefix_hot_evictions"] == 1
    assert not stats["prefix_hot_bytes"]
    rt.clear_litecache()
    assert not rt.stats()["assigned_pages"]
