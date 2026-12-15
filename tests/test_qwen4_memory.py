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


def _config() -> Any:
    module = pytest.importorskip("transformers.models.qwen4_moe.configuration_qwen4_moe")
    return module.Qwen4MoeTextConfig(
        num_hidden_layers=4, layer_types=["linear_attention", "indexed_attention"] * 2,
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
    monkeypatch.setattr(runtime.decode, "can_pair", lambda states: True)

    def fault(states: list[Any]) -> None:
        runtime.decode.advance(states[0])
        raise RuntimeError("failed nested GPU work")

    monkeypatch.setattr(runtime.decode, "advance_pair", fault)
    with pytest.raises(RuntimeError, match="nested GPU"):
        runtime.advance_batch()
    assert not runtime.memory.caches and not runtime.stats()["active_handles"]
    assert runtime.stats()["free_pages"] == stats["total_pages"]
