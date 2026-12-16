"""M10 page ownership independent of model and GPU availability."""

from collections import deque
from io import BytesIO
from pathlib import Path
from random import Random
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mini_pd_engine import CapacityError
from mini_pd_engine.qwen4_memory import Layout, Lease, Qwen4Memory
from mini_pd_engine.qwen4_runtime import Qwen4Runtime

CPU = torch.device("cpu")
LAYOUT = Layout((1, 3), 2, 8, 192, 256)


def test_random_reuse_and_noncontiguous_page_boundaries() -> None:
    pool = Qwen4Memory(LAYOUT, CPU, 128, 4, 512)
    rng = Random(113)
    live: list[Lease] = []
    for _ in range(2000):
        if not live or (len(live) < 4 and rng.random() < .4):
            live.append(pool.reserve(rng.randint(1, 128)))
        elif rng.random() < .55:
            lease = rng.choice(live)
            lease.grow(rng.randint(lease.length, lease.limit))
            assert lease.table[:len(lease.pages)].tolist() == lease.pages
            assert (lease.table[len(lease.pages):] == -1).all()
        else:
            lease = live.pop(rng.randrange(len(live)))
            lease.release()
            with pytest.raises(ValueError, match="expired"):
                lease.release()
        assert sorted([*pool.free, *(page for r in live for page in r.pages)]) == list(range(pool.capacity))
        assert pool.reserved == sum(pool.blocks(r.limit) for r in live)
    for lease in live:
        lease.release()
    assert len(pool.free) == pool.capacity and not pool.reserved
    assert pool.stats()["peak_tail_tokens"] <= 4 * 15


def test_growth_failure_restores_pages_and_table() -> None:
    class Fault(deque[int]):
        def popleft(self) -> int:
            if len(self) == 2:
                raise MemoryError("injected after first page")
            return super().popleft()

    pool = Qwen4Memory(LAYOUT, CPU, 64, 1, 64)
    lease = pool.reserve(64)
    lease.grow(16)
    pool.free = Fault(pool.free)
    original = list(pool.free)
    table = lease.table.clone()
    with pytest.raises(MemoryError):
        lease.grow(49)
    assert list(pool.free) == original and torch.equal(lease.table, table)
    assert lease.length == 16 and len(lease.pages) == 1 and pool.failures == 1
    pool.free = deque(pool.free)
    lease.grow(64)
    assert lease.rows(15, 18).tolist() == [15, 32, 33]
    for start, stop in [(-1, 1), (0, 65), (20, 0)]:
        with pytest.raises(ValueError):
            lease.rows(start, stop)
    with pytest.raises(ValueError):
        lease.grow(65)
    lease.release()


def test_reservation_includes_state_table_workspace_and_tail() -> None:
    ref = Qwen4Memory(LAYOUT, CPU, 64, 2, 128, workspace_bytes=128)
    cap = ref.fixed_bytes + 3 * ref.page_bytes
    pool = Qwen4Memory(LAYOUT, CPU, 64, 2, 128, workspace_bytes=128, budget_bytes=cap)
    assert pool.capacity == 3 and pool.stats()["managed_budget_bytes"] == cap
    a = pool.reserve(17)
    assert len(pool.free) == 3 and pool.reserved == 2
    with pytest.raises(CapacityError):
        pool.reserve(17)
    b = pool.reserve(16)
    a.grow(17)
    b.grow(16)
    assert pool.tail_tokens() == 15 and not pool.free
    assert a.full_pages == (0,) and b.full_pages == (1,)
    assert pool.stats()["peak_tail_bytes"] == 15 * pool.page_bytes // 16
    a.release()
    assert pool.stats()["free_runs"] == 2
    with pytest.raises(ValueError, match="expired"):
        _ = a.full_pages
    b.release()
    with pytest.raises(CapacityError):
        Qwen4Memory(LAYOUT, CPU, 64, 2, 128, workspace_bytes=128, budget_bytes=cap - 3 * ref.page_bytes)
    with pytest.raises(ValueError):
        pool.reserve(0)
    with pytest.raises(ValueError):
        Qwen4Memory(LAYOUT, CPU, 64, 1, 64, page_size=3)


def test_benchmark_page_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_m10 import check_pages
    pool = Qwen4Memory(LAYOUT, CPU, 64, 1, 64)
    lease = pool.reserve(32)
    lease.grow(17)
    with pytest.raises(RuntimeError):
        check_pages({"stats": pool.stats()})
    lease.release()
    check_pages({"cancel_after_t2": pool.stats()})


def test_boundary_audit_rejects_changed_output(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import run_m10

    class Engine:
        def __init__(self, model: Any, *, paged: bool, **kwargs: Any) -> None:
            self.next_request = None
            self.changed = paged and model

        def submit(self, name: str, prompt: list[int], count: int, **kwargs: Any) -> None:
            self.next_request = count
            cache = SimpleNamespace(layers=[SimpleNamespace(keys=torch.ones(1))])
            kwargs["on_prefill"](torch.ones(1), cache)

        def advance(self) -> Any:
            self.next_request = (self.next_request - 1) or None
            return SimpleNamespace(token_id=int(self.changed))

        def stats(self) -> dict[str, int]:
            return dict(active=0, reserved_tokens=0, active_handles=0, occupied_slots=0, total_pages=1,
                        free_pages=1, peak_pages=1, state_slots=0, reserved_pages=0, assigned_pages=0)

    monkeypatch.setattr(run_m10, "Qwen4Runtime", Engine)
    assert len(run_m10.boundaries(False)) == 8
    with pytest.raises(RuntimeError, match="output_ids"):
        run_m10.boundaries(True)


def _config(depth: int = 4) -> Any:
    module = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    return module.Qwen4MoeTextConfig(
        num_hidden_layers=depth, layer_types=["linear_attention", "indexed_attention"] * 2
        + ["linear_attention"] * (depth-4),
        ple_layer_ids=[1], eos_token_id=9, num_key_value_heads=2, head_dim=256,
    )


def test_overlay_index_tail_and_private_writes() -> None:
    config = _config()
    from mini_pd_engine.qwen4_connector import _Pack, _Restore
    from mini_pd_engine.qwen4_paged import logical_cache, bind_cache, receive_cache
    pool = Qwen4Memory(Layout.from_config(config, 64), CPU, 64, 2, 128)
    a, b = pool.reserve(64), pool.reserve(64)
    cache, other = bind_cache(a, config), bind_cache(b, config)
    for lease, instance, value in ((a, cache, 3), (b, other, -2)):
        for start, end in ((0, 15), (15, 17), (17, 64)):
            lease.grow(end)
            lease.append_rows = lease.rows(start, end)
            keys = torch.full((1, 2, end - start, 256), value, dtype=torch.bfloat16)
            for i in pool.layout.layers:
                layer = instance.layers[i]
                k, v = layer.update(keys, -keys)
                assert k.shape[2] == end and k.eq(value).all() and v.eq(-value).all()
                assert layer.paging()["logical_length"] == end
                assert layer.paging()["page_table"].data_ptr() == lease.table.data_ptr()
                first, last = start // 4, (end + 3) // 4
                compressed = torch.arange(first, last).reshape(1, -1, 1)
                tail = torch.full((1, 4, 256), end)
                result = layer.update_compressed_states(compressed, torch.empty(0), end - start, 4, tail=tail)
                assert result.flatten().tolist() == list(range(last))
                assert layer.compression_tails["indexer"] is tail
    compact = logical_cache(cache)
    assert compact.layers[1].keys.eq(3).all() and not hasattr(compact.layers[1], "lease")
    assert logical_cache(other).layers[1].keys.eq(-2).all()
    assert receive_cache(a, config, cache, 64) is cache
    # The other active slot and the free-list must not cross the wire.
    metadata = BytesIO()
    pack = _Pack(metadata, CPU)
    pack.dump(compact)
    assert pack.logical < pool.stats()["kv_arena_bytes"]
    wire = _Restore(metadata.getvalue(), pack.materialize()).load()
    assert wire.layers[1].keys.shape[2] == 64 and wire.layers[1].keys.eq(3).all()
    remote = Qwen4Memory(pool.layout, CPU, 64, 1, 64).reserve(64)
    with pytest.raises(ValueError, match="compact"):
        receive_cache(remote, config, cache, 64)
    restored = logical_cache(receive_cache(remote, config, wire, 64))
    for i in pool.layout.layers:
        assert restored.layers[i].keys.eq(3).all() and restored.layers[i].values.eq(-3).all()
        for field in ("compressed_states", "compression_tails"):
            result = getattr(restored.layers[i], field)["indexer"]
            source = getattr(wire.layers[i], field)["indexer"]
            assert torch.equal(source, result) and result.data_ptr() != source.data_ptr()
    remote.release()
    address = a.table.data_ptr()
    a.release()
    with pytest.raises(ValueError, match="expired"):
        cache.layers[1].logical()
    c = pool.reserve(64)
    assert c.table.data_ptr() == address
    assert bind_cache(c, config) is cache and not cache.layers[1].compression_tails
    assert cache.layers[1].length == 0
    b.release()
    c.release()


def test_runtime_cancel_failure_and_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()

    class FakeModel:
        def __init__(self) -> None:
            self.config = config

        def __call__(self, input_ids: torch.Tensor, cache: Any, **kwargs: Any) -> Any:
            x = torch.ones(1, 2, input_ids.numel(), 256, dtype=torch.bfloat16)
            for i in (1, 3):
                cache.layers[i].append_paged(x, -x)
            if input_ids[0, 0].item() == 7:
                raise RuntimeError("injected after append")
            return SimpleNamespace(logits=torch.ones(1, 1, 8), cache=cache)

    model = SimpleNamespace(weights=SimpleNamespace(device=CPU, dtype=torch.bfloat16), model=FakeModel(),
                            qsa_decode="indexed", eos=frozenset(), segments=None, sparse_segments=None,
                            short_segments=None)
    runtime = Qwen4Runtime(model, context_tokens=32, max_active=2, paged=True, chunk_tokens=16)
    a = runtime.submit("a", [1] * 31, 1, tenant="T")
    runtime.advance()
    assert runtime.stats()["assigned_pages"] == 1
    assert runtime.cancel("a", a)
    runtime.submit("b", [7], 2, tenant="T")
    with pytest.raises(RuntimeError, match="injected"):
        runtime.advance()
    runtime.submit("c", [1] * 31, 1, tenant="T")
    runtime.submit("d", [1], 2, tenant="T")
    with pytest.raises(CapacityError):
        runtime.submit("e", [1], 1, tenant="T")
    while runtime.next_request:
        runtime.advance()
    stats = runtime.stats()
    assert stats["free_pages"] == stats["total_pages"] and not stats["state_slots"]
    assert stats["admission_rejections"] == 1 and not stats["active_handles"]

    # Byte credits may run out while a slot and logical tokens remain available.
    cap = stats["fixed_budget_bytes"] + stats["page_bytes"]
    limited = Qwen4Runtime(model, context_tokens=32, max_active=2, paged=True, memory_budget_bytes=cap)
    with pytest.raises(ValueError):
        limited.submit("zero", [], 1, tenant="T")
    with pytest.raises(CapacityError):
        limited.submit("large", [1] * 16, 1, tenant="T")
    assert limited.next_request is None and limited.stats()["page_failures"] == 1
    assert limited.stats()["admission_rejections"] == 1 and not limited.stats()["reserved_tokens"]
    limited.submit("fits", [1] * 15, 1, tenant="T")
    assert limited.advance().finish_reason == "length"
    assert limited.stats()["free_pages"] == 1

    # Both requests fit the token budget, but only one page can be live.
    queued = Qwen4Runtime(model, context_tokens=32, paged=True, memory_budget_bytes=cap, max_waiting=1)
    queued.submit("first", [1] * 15, 1, tenant="T")
    queued.submit("next", [2], 2, tenant="U")
    assert queued.stats()["waiting"] == 1 and queued.stats()["reserved_pages"] == 1
    assert queued.advance().request_id == "first"
    assert not queued.stats()["waiting"] and queued.stats()["reserved_pages"] == 1
    while queued.next_request:
        queued.advance_batch()
    assert queued.stats()["free_pages"] == 1

    runtime.submit("left", [1] * 13, 8, tenant="T")
    runtime.submit("right", [2] * 16, 8, tenant="U")
    while runtime._prefill:
        runtime.advance()
    monkeypatch.setattr(runtime.decode, "can_batch", lambda states: True)

    def fault(states: list[Any]) -> None:
        runtime.decode.advance(states[0])
        raise RuntimeError("failed nested GPU work")

    monkeypatch.setattr(runtime.decode, "advance_joint", fault)
    with pytest.raises(RuntimeError, match="nested GPU"):
        runtime.advance_batch()
    assert not runtime.memory.caches and not runtime.stats()["active_handles"]
    assert runtime.stats()["free_pages"] == stats["total_pages"]


@pytest.mark.parametrize("outcome", ["complete", "cancel", "timeout", "fault", "peer_done", "interruptions"])
def test_partial_prefill_ownership(outcome: str, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config(40 if outcome == "interruptions" else 4)
    from mini_pd_engine.qwen4_paged import bind_cache, logical_cache, receive_cache

    calls: list[tuple[int, int]] = []

    def layer(i: int, x: torch.Tensor, **kw: Any) -> torch.Tensor:
        pos = kw["position_embeddings"]
        assert pos.shape == (3, 1, x.shape[1])
        calls.append((i, int(pos[0, 0, 0])))
        if i == 2 and outcome == "fault":
            raise RuntimeError("injected during resume")
        if i in (1, 3):
            keys = kw["ple_input_ids"][:, None, :, None].expand(-1, 2, -1, 256).bfloat16()
            kw["cache"].layers[i].append_paged(keys, -keys)
        return x + 1 if i < 4 else x

    class FakeModel:
        def __init__(self) -> None:
            from functools import partial

            self.config = config
            self.model = SimpleNamespace(
                config=config, layers=[partial(layer, i) for i in range(config.num_hidden_layers)],
                embed_tokens=lambda ids: ids.unsqueeze(-1).bfloat16(),
                rotary_emb=lambda x, pos: pos, hyper_connection_mixer=lambda x: x[..., :1],
            )

        def lm_head(self, x: torch.Tensor) -> torch.Tensor:
            assert x.shape == (1, 1, 1) and x.item() == 7
            return torch.arange(8).view(1, 1, -1)

        def __call__(self, input_ids: torch.Tensor, cache: Any, **kwargs: Any) -> Any:
            keys = input_ids[:, None, :, None].expand(-1, 2, -1, 256).bfloat16()
            for i in (1, 3):
                cache.layers[i].append_paged(keys, -keys)
            return SimpleNamespace(logits=torch.arange(8).view(1, 1, -1), cache=cache)

    model = SimpleNamespace(weights=SimpleNamespace(device=CPU, dtype=torch.bfloat16), model=FakeModel(),
                            qsa_decode="indexed", eos=frozenset(), segments=None, sparse_segments=None,
                            short_segments=None, supports_verification=False)
    if outcome == "interruptions":
        monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
        import check_m12
        from run_m11 import trial

        monkeypatch.setattr(check_m12, "make_prompt", lambda n, seed=113: [3]*(17 if n == 3583 else 33))
        monkeypatch.setattr(check_m12, "CHUNK", 16)
        runtime = Qwen4Runtime(model, context_tokens=1024, paged=True, chunk_tokens=16, prefill_slice_layers=4)
        _, ref = trial(runtime, {"a": [3]*17}, 512, batch=False, audit=True)
        result = check_m12.interruptions(runtime, ref["a"])
        assert result["survivor_ids"] == 512 and result["stats"]["admission_rejections"] == 3
        return
    runtime = Qwen4Runtime(model, context_tokens=32, paged=True, chunk_tokens=16, prefill_slice_layers=2)
    runtime.submit("a", [1], 4 if outcome == "peer_done" else 9, tenant="A")
    assert runtime.advance().token_index == 0
    seen: list[int] = []
    attempt = runtime.submit("b", [3]*31, 1, tenant="B",
                             on_prefill=lambda _, cache: seen.append(cache.layers[3].keys.shape[2]))
    assert [runtime.advance().token_index for _ in range(2)] == [1, 2]
    assert not runtime.advance_batch() and runtime.next_request == "a"
    state = runtime._requests["b"]
    lease = state.lease
    assert lease and lease.length == 16 and not lease.full_pages and not state.offset
    assert state.partial and state.partial.layer == 2 and not seen
    assert state.cache.layers[1].length == 16 and not state.cache.layers[3].length
    assert runtime.stats()["prefill_chunks"] == runtime.stats()["prefill_yields"] == 1
    with pytest.raises(ValueError, match="committed"):
        logical_cache(state.cache)
    with pytest.raises(ValueError, match="inconsistent"):
        receive_cache(lease, config, state.cache, 16)
    with pytest.raises(ValueError, match="partial"):
        bind_cache(lease, config)
    assert runtime.advance().token_index == 3 and runtime.next_request == "b"
    if outcome == "cancel":
        assert runtime.cancel("b", attempt)
    elif outcome == "timeout":
        state.deadline = 0
        event = runtime.advance()
        assert event.finish_reason == "timeout" and event.token_id is None
    elif outcome == "fault":
        with pytest.raises(RuntimeError, match="injected"):
            runtime.advance()
    else:
        assert not runtime.advance_batch() and state.offset == 16 and lease.full_pages == (lease.pages[0],)
    if outcome in ("cancel", "timeout", "fault"):
        assert not state.partial and not seen and lease.slot not in lease.pool.caches
        runtime.submit("b", [2], 1, tenant="C")
        assert not runtime.cancel("b", attempt)
        assert runtime._requests["b"].lease.slot == lease.slot
        runtime.prefill_slice_layers = 0
    events = []
    while runtime.next_request:
        events.extend(runtime.advance_batch())
    assert [e.token_id for e in events if e.request_id == "b"] == [7]
    assert [e.token_index for e in events if e.request_id == "a"] == (
        [] if outcome == "peer_done" else list(range(4, 9))
    )
    if outcome in ("complete", "peer_done"):
        assert seen == [31]
        offsets = [0, 16] if outcome == "complete" else [0]
        assert calls == [(i, start) for start in offsets for i in range(4)]
    assert not runtime.stats()["assigned_pages"] and not runtime.stats()["active_handles"]


def _round_model() -> SimpleNamespace:
    config = _config()

    class FakeModel:
        def __init__(self) -> None:
            self.config = config

        def __call__(self, input_ids: torch.Tensor, cache: Any, **kwargs: Any) -> Any:
            keys = torch.ones(1, 2, input_ids.numel(), 256, dtype=torch.bfloat16)
            for i in (1, 3):
                cache.layers[i].append_paged(keys, -keys)
            return SimpleNamespace(logits=torch.ones(1, 1, 8), cache=cache)

    return SimpleNamespace(weights=SimpleNamespace(device=CPU, dtype=torch.bfloat16), model=FakeModel(),
                           qsa_decode="indexed", eos=frozenset(), segments=None, sparse_segments=None,
                           short_segments=None, supports_verification=False)


@pytest.mark.parametrize("waiting", [False, True])
def test_last_chunk_protects_decode_suffix_during_refill(monkeypatch: pytest.MonkeyPatch, waiting: bool) -> None:
    runtime = Qwen4Runtime(_round_model(), context_tokens=32, max_active=4, max_waiting=1, paged=True,
                           adaptive_decode=True, prefill_slice_layers=4, slice_round=True, chunk_round=True)
    attempts = {k: runtime.submit(k, [1], 5 if k == "a" else 20, tenant="test") for k in "abcd"}
    if waiting:
        runtime.submit("e", [1], 1, tenant="test")
    while not runtime._requests["d"].output:
        runtime.advance_batch()
    assert not runtime._prefill
    monkeypatch.setattr(runtime.decode, "can_batch", lambda states: len(states) == 2)
    monkeypatch.setattr(runtime.decode, "advance_joint", lambda states: [runtime.decode.advance(s) for s in states])
    a, b = runtime.advance_batch()
    assert (a.request_id, a.finish_reason, b.request_id) == ("a", "length", "b")
    if not waiting:
        runtime.submit("e", [1], 1, tenant="test")
    assert runtime._pending_round == {attempts["c"], attempts["d"]}
    assert [event.request_id for event in runtime.advance_batch()] == ["c", "d"]
    assert not runtime._pending_round
    assert runtime.advance_batch()[0].request_id == "e"
    while runtime.next_request:
        runtime.advance_batch()
    assert not runtime._pending_round and not runtime.memory.active


@pytest.mark.parametrize("boundary", [False, True])
def test_chunk_round_and_stable_reuse(boundary: bool) -> None:
    runtime = Qwen4Runtime(_round_model(), context_tokens=32, max_active=4, paged=True, chunk_tokens=4,
                           prefill_slice_layers=4, slice_round=True, chunk_round=boundary, stable_slots=True)
    for cycle in range(2):
        attempts = {k: runtime.submit(k, [1], 20, tenant="test", ignore_eos=True) for k in "abc"}
        runtime.submit("long", [1]*9, 1, tenant="test")
        assert [runtime._requests[k].lease.slot for k in "abc"] == [0, 1, 2]
        while not runtime._requests["c"].output:
            runtime.advance_batch()
        assert runtime._pending_round == (set(attempts.values()) if boundary else set())
        for _ in range(2):
            served = []
            while runtime.next_request != "long":
                served.append(runtime.advance_batch()[0].request_id)
            assert len(set(served)) == len(served) == (3 if boundary else 2)
            assert not runtime.advance_batch()
        for k in "abc":
            assert runtime.cancel(k, attempts[k])
        assert not runtime._pending_round
        assert runtime.advance_batch()[0].finish_reason == "length"
        assert not runtime.next_request and not runtime.memory.active
        assert runtime.stats()["free_pages"] == runtime.stats()["total_pages"]


def test_shared_page_pins_and_multilayer_cow() -> None:
    pool = Qwen4Memory(LAYOUT, CPU, 64, 2, 128)
    owner, reader = pool.reserve(64), pool.reserve(64)
    owner.grow(21)
    for i, arena in pool.kv.items():
        arena.fill_(-1)
        arena.index_fill_(3, owner.rows(0, 21), i)
    pin = owner.pin()
    reader.attach(pin)
    table = reader.table.data_ptr()
    common, tail = owner.pages
    assert pool.refs[common] == pool.refs[tail] == 3
    assert pool.stats()["saved_active_pages"] == 2
    pool.unpin(pin)
    assert pool.refs[tail] == 2
    reader.grow(40)
    assert reader.table.data_ptr() == table
    assert pool.refs[common] == 2 and pool.refs[tail] == 1
    assert reader.pages[0] == common and reader.pages[1] != tail
    assert pool.cow_tokens == 5 and pool.cow_pages == 1
    for i, arena in pool.kv.items():
        assert arena.index_select(3, reader.rows(0, 21)).eq(i).all()
        assert arena.index_select(3, reader.rows(21, 40)).eq(-1).all()
        arena.index_fill_(3, reader.rows(21, 40), 7)
        assert arena.index_select(3, owner.rows(0, 21)).eq(i).all()
    reader.grow(41)
    assert pool.cow_pages == 1
    owner.release()
    assert pool.refs[common] == 1 and pool.refs[tail] == 0
    reader.release()
    with pytest.raises(ValueError, match="expired"):
        pool.unpin(pin)
    empty = pool.reserve(64)
    with pytest.raises(ValueError, match="expired"):
        empty.attach(pin)
    empty.release()
    assert not any(pool.refs) and sorted(pool.free) == list(range(pool.capacity))


def test_cow_pressure_and_failed_growth_do_not_publish() -> None:
    pool = Qwen4Memory(LAYOUT, CPU, 16, 1, 16)
    a = pool.reserve(16)
    a.grow(7)
    a.partial_start = 0
    with pytest.raises(ValueError, match="committed"):
        a.pin()
    a.partial_start = None
    pin = a.pin()
    foreign = Qwen4Memory(LAYOUT, CPU, 16, 1, 16).reserve(16)
    with pytest.raises(ValueError, match="incompatible"):
        foreign.attach(pin)
    foreign.release()
    with pytest.raises(CapacityError):
        a.grow(8)
    assert a.length == 7 and pool.refs == [2] and a.table.tolist() == [0]
    pool.unpin(pin)
    a.grow(8)
    assert pool.refs == [1] and not pool.cow_pages
    a.release()

    class Fault(deque[int]):
        def popleft(self) -> int:
            if len(self) == 2:
                raise MemoryError("injected COW allocation failure")
            return super().popleft()

    pool = Qwen4Memory(LAYOUT, CPU, 64, 1, 64)
    a = pool.reserve(64)
    a.grow(7)
    pin = a.pin()
    before = a.table.clone()
    free = list(pool.free)
    pool.free = Fault(free)
    with pytest.raises(MemoryError, match="COW"):
        a.grow(18)
    assert a.pages == list(pin.pages) and a.length == 7 and pool.refs[a.pages[0]] == 2
    assert list(pool.free) == free and torch.equal(before, a.table) and not pool.cow_pages
    a.release(failed=True)
    pool.unpin(pin)
    assert sorted(pool.free) == list(range(pool.capacity))


def test_random_pins_forks_and_recycling_preserve_ownership() -> None:
    from collections import Counter
    from mini_pd_engine.qwen4_memory import PagePin

    rng = Random(133)
    pool = Qwen4Memory(LAYOUT, CPU, 64, 4, 256)
    leases: list[Lease] = []
    pins: list[PagePin] = []
    for _ in range(1200):
        op = rng.randrange(5)
        if op == 0 and pool.slots:
            lease = pool.reserve(64)
            if pins and rng.randrange(2):
                lease.attach(rng.choice(pins))
            leases.append(lease)
        elif op == 1 and leases:
            lease = rng.choice(leases)
            end = rng.randint(lease.length, 64)
            before = lease.length
            try:
                lease.grow(end)
            except CapacityError:
                assert lease.length == before
            else:
                if end > before:
                    assert all(pool.refs[p] == 1 for p in lease.pages[before // 16:])
        elif op == 2 and leases:
            lease = rng.choice(leases)
            if lease.length:
                pins.append(lease.pin())
        elif op == 3 and pins:
            pool.unpin(pins.pop(rng.randrange(len(pins))))
        elif op == 4 and leases:
            leases.pop(rng.randrange(len(leases))).release()
        pinned = Counter(p for pin in pins for p in pin.pages)
        active = Counter(p for lease in leases for p in lease.pages)
        assert set(pins) == pool.pins and len(pinned) == pool.pinned_pages
        assert len(pool.free) == len(set(pool.free))
        for p in range(pool.capacity):
            assert pool.refs[p] == active[p] + pinned[p] and pool.pin_refs[p] == pinned[p]
            assert (p in pool.free) == (pool.refs[p] == 0)
        for lease in leases:
            assert lease.table[:len(lease.pages)].tolist() == lease.pages
    for pin in pins:
        pool.unpin(pin)
    for lease in leases:
        lease.release()
    assert not any(pool.refs) and sorted(pool.free) == list(range(pool.capacity))
