"""M9 ownership, admission, cancellation and deterministic interleaving on CPU."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mini_pd_engine import CapacityError, qwen4_runtime as rt
from mini_pd_engine.cache import CacheManager
from mini_pd_engine.qwen4 import ReferenceModel, generate
from mini_pd_engine.qwen4_graph import SegmentedDecode, ShortQSAWorkspace


class Tiny:
    model = SimpleNamespace(layers=[])
    config = SimpleNamespace(max_position_embeddings=32, vocab_size=64)

    def __call__(
        self, *, input_ids: torch.Tensor, cache: list[int] | None, use_cache: bool, logits_to_keep: int,
    ) -> SimpleNamespace:
        assert use_cache and logits_to_keep == 1
        ids = (cache or []) + input_ids[0].tolist()
        logits = torch.zeros(1, 1, 64)
        logits[0, 0, sum(ids) % 64] = 1
        return SimpleNamespace(logits=logits, past_key_values=ids)


def model() -> ReferenceModel:
    return ReferenceModel(Tiny(), SimpleNamespace(device=torch.device("cpu")), None, frozenset({63}))


def drain(runtime: rt.Qwen4Runtime) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    while runtime.next_request:
        event = runtime.advance()
        if event:
            assert event.token_id is not None
            tokens = result.setdefault(event.request_id, [])
            assert event.token_index == len(tokens)
            tokens.append(event.token_id)
    assert runtime.advance() is None
    assert not any(runtime.stats()[k] for k in ("active", "active_handles", "occupied_slots", "reserved_tokens"))
    return result


def test_local_connector_single_use_no_copy() -> None:
    manager = CacheManager("test")
    channel = rt.LocalConnector(manager, "a", "1")
    payload = torch.zeros(1)
    assert channel.publish(payload, [3], 2) == 0
    source = channel.ref
    assert source is not None and source.owner == "prefill"
    with pytest.raises(ValueError):
        channel.publish(payload, [3], 2)
    assert channel.receive()[0] is payload
    with pytest.raises(ValueError, match="stale"):
        manager.get(source, owner="prefill")
    with pytest.raises(ValueError):
        channel.receive()
    channel.release()
    assert manager.active_count == 0


def test_interleaved_matches_independent_and_partial_prefill() -> None:
    reference = model()
    runtime = rt.Qwen4Runtime(reference, context_tokens=32, chunk_tokens=2, decode_burst=1)
    prompts = {"A": [1, 2, 3], "B": [4, 5, 6, 7, 8]}
    seen: list[list[int]] = []
    for name, prompt in prompts.items():
        runtime.submit(name, prompt, 6, tenant=name, on_prefill=lambda _, ids: seen.append(ids))
    assert runtime.advance() is None and runtime.next_request == "B"
    assert runtime.advance() is None and runtime.next_request == "A"
    assert drain(runtime) == {
        name: generate(reference, p, 6, context_tokens=32, prefill_chunk_tokens=2)["output_ids"]
        for name, p in prompts.items()
    }
    assert seen == list(prompts.values())
    assert runtime.stats()["prefill_chunks"] == 5
    assert runtime.stats()["handoffs"] == 2 and runtime.stats()["decode_steps"] == 10


def test_admission_eos_cancel_and_stale_attempt() -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=8, token_budget=9, chunk_tokens=1)
    for tokens, limit in (([], 2), ([64], 1), ([1], 0), ([1], 8)):
        with pytest.raises(ValueError):
            runtime.submit("x", tokens, limit, tenant="org")
    old = runtime.submit("A", [1] * 7, 1, tenant="org")
    with pytest.raises(ValueError):
        runtime.submit("A", [2], 1, tenant="org")
    with pytest.raises(CapacityError):
        runtime.submit("B", [3], 1, tenant="org")
    assert runtime.advance() is None
    assert runtime.cancel("A", old)
    runtime.submit("A", [63], 3, tenant="org")
    assert not runtime.cancel("A", old)
    assert runtime.advance().finish_reason == "stop"
    runtime.submit("A", [1] * 7, 1, tenant="org")
    assert drain(runtime) == {"A": [7]} and runtime.stats()["handoffs"] == 0
    live = runtime.submit("A", [3], 3, tenant="org")
    runtime.submit("B", [2], 2, tenant="other")
    assert runtime.advance().token_index == 0
    assert runtime.stats()["occupied_slots"] == 1 and runtime.cancel("A", live)
    assert drain(runtime) == {"B": [2, 4]}


def test_timeout_error_and_thread_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=16)
    with ThreadPoolExecutor(1) as pool, pytest.raises(RuntimeError, match="owner"):
        pool.submit(runtime.advance).result()
    monkeypatch.setattr(rt, "monotonic", lambda: 1)
    runtime.submit("A", [1], 2, tenant="t", timeout_s=1)
    monkeypatch.setattr(rt, "monotonic", lambda: 2)
    assert runtime.advance().finish_reason == "timeout"
    runtime.submit("B", [1], 3, tenant="t", on_prefill=lambda *_: runtime.advance())
    with pytest.raises(RuntimeError, match="non-reentrant"):
        runtime.advance()
    runtime.submit("C", [4], 3, tenant="t")
    runtime.advance()
    with monkeypatch.context() as scoped:
        def fail(_: rt.RequestState) -> int:
            raise RuntimeError("test failure")

        scoped.setattr(runtime.decode, "advance", fail)
        with pytest.raises(RuntimeError, match="test failure"):
            runtime.advance()
    runtime.submit("C", [2], 2, tenant="t")
    assert drain(runtime) == {"C": [2, 4]}


def test_slots_use_private_fixed_buffers_and_rebind(monkeypatch: pytest.MonkeyPatch) -> None:
    template = SegmentedDecode(Tiny(), None, {}, replay=True, short=ShortQSAWorkspace((), 16))
    reference = ReferenceModel(Tiny(), SimpleNamespace(device=torch.device("cpu")), None, frozenset(),
                               short_segments=template, host_ple=True)
    runtime = rt.Qwen4Runtime(reference, context_tokens=16)
    bound: list[SegmentedDecode] = []

    def bind(self: SegmentedDecode, cache: list[int]) -> None:
        bound.append(self)
        self.ple_staged[0] = torch.tensor(cache)

    def step(self: SegmentedDecode, ids: torch.Tensor, cache: list[int], position: int,
             *, ple_history: list[int], **_: Any) -> torch.Tensor:
        assert self.ple_staged[0].tolist() == ple_history[:-1] and position == len(ple_history) - 1
        self.ple_staged[0] = torch.cat((self.ple_staged[0], ids.flatten()))
        return Tiny()(input_ids=ids, cache=ple_history[:-1], use_cache=True, logits_to_keep=1).logits

    monkeypatch.setattr(SegmentedDecode, "begin_request", bind)
    monkeypatch.setattr(SegmentedDecode, "step", step)
    runtime.submit("A", [1], 6, tenant="t")
    runtime.submit("B", [2], 5, tenant="t")
    assert drain(runtime) == {"A": [1, 2, 4, 8, 16, 32], "B": [2, 4, 8, 16, 32]}
    assert bound[0] is not bound[1] and bound[0].short is not bound[1].short
    runtime.submit("C", [3], 2, tenant="t")
    assert drain(runtime) == {"C": [3, 6]} and bound[2] in bound[:2]


def test_bind_failure_releases_handle_and_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = SegmentedDecode(Tiny(), None, {}, replay=True)
    reference = ReferenceModel(Tiny(), SimpleNamespace(device=torch.device("cpu")), None, frozenset(),
                               segments=graph)
    runtime = rt.Qwen4Runtime(reference, context_tokens=16, max_active=1)

    def fail(*_: Any) -> None:
        raise RuntimeError("invalid bindings")

    monkeypatch.setattr(SegmentedDecode, "begin_request", fail)
    runtime.submit("fail", [4], 3, tenant="t")
    with pytest.raises(RuntimeError, match="invalid bindings"):
        runtime.advance()
    assert runtime.stats()["retained_graphs"] == 0
    runtime.submit("ok", [2], 1, tenant="t")
    assert drain(runtime) == {"ok": [2]}


def test_past_deadline_suppresses_computed_token(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=8)
    monkeypatch.setattr(rt, "monotonic", lambda: 1.0)

    def timeout(*_: Any) -> None:
        monkeypatch.setattr(rt, "monotonic", lambda: 3.0)

    runtime.submit("A", [2], 2, tenant="x", timeout_s=1.0, on_prefill=timeout)
    event = runtime.advance()
    assert event is not None and event.token_id is None and event.finish_reason == "timeout"
    assert drain(runtime) == {}


def test_reject_invalid_handoff_history() -> None:
    manager = CacheManager("mismatch")
    connector = rt.LocalConnector(manager, "id", "attempt")
    connector.publish([1], [1], 2)
    state = rt.RequestState("id", "attempt", "tenant", (2,), 2)
    with pytest.raises(ValueError, match="does not match"):
        rt.DecodeExecutor(model()).begin(state, connector, 0)
    connector.release()
    assert not manager.active_count
