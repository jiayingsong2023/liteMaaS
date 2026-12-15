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


def test_waiter_expires_before_admission(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=8, max_active=1, max_waiting=2)
    monkeypatch.setattr(rt, "monotonic", lambda: 1.0)
    runtime.submit("active", [2], 3, tenant="t")
    runtime.submit("pending", [3], 1, tenant="t")
    attempt = runtime.submit("expires", [4], 1, tenant="t", timeout_s=1.0)
    monkeypatch.setattr(rt, "monotonic", lambda: 2.0)
    assert runtime.advance_batch() == (rt.Event("expires", attempt, 0, None, "timeout"),)
    assert runtime.stats()["waiting"] == 1 and runtime.stats()["reserved_tokens"] == 4
    assert drain(runtime) == {"active": [2, 4, 8], "pending": [3]}


def test_waiting_queue_fifo_cancel_and_token_credit() -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=12, token_budget=8, max_waiting=2)
    runtime.submit("a", [1], 5, tenant="t")
    old = runtime.submit("b", [2], 2, tenant="t")
    runtime.submit("c", [3], 1, tenant="t")
    assert runtime.stats()["waiting"] == 2 and runtime.stats()["reserved_tokens"] == 6
    with pytest.raises(CapacityError):
        runtime.submit("overflow", [1], 1, tenant="t")
    with pytest.raises(ValueError):
        runtime.submit("c", [2], 1, tenant="t")
    assert not runtime.cancel("b", "stale")
    assert runtime.cancel("b", old)
    assert runtime.stats()["waiting"] == 0 and runtime.stats()["reserved_tokens"] == 8
    with pytest.raises(CapacityError):
        runtime.submit("impossible", [1], 8, tenant="t")
    assert drain(runtime) == {"a": [1, 2, 4, 8, 16], "c": [3]}


def _two_ready(monkeypatch: pytest.MonkeyPatch) -> rt.Qwen4Runtime:
    runtime = rt.Qwen4Runtime(model(), context_tokens=16, max_waiting=2, decode_burst=1)
    runtime.submit("a", [1], 8, tenant="t")
    assert runtime.advance_batch()[0].token_id == 1
    runtime.submit("b", [2], 5, tenant="t")
    runtime.advance_batch()
    runtime.advance_batch()
    assert len(runtime._decode) == 2 and not runtime.pair_ready()
    monkeypatch.setattr(runtime.decode, "can_batch", lambda states: True)
    return runtime


def test_pair_eos_then_refill_and_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _two_ready(monkeypatch)
    monkeypatch.setattr(rt, "monotonic", lambda: 1.0)
    runtime.submit("c", [4], 2, tenant="t", timeout_s=1.0)

    def pair(states: list[rt.RequestState]) -> list[int]:
        assert [s.request_id for s in states] == ["a", "b"]
        for s, token in zip(states, (63, 4), strict=True):
            s.output.append(token)
        monkeypatch.setattr(rt, "monotonic", lambda: 3.0)
        return [63, 4]

    monkeypatch.setattr(runtime.decode, "advance_joint", pair)
    a, b = runtime.advance_batch()
    assert a.finish_reason == "stop" and a.token_index == 2
    assert b.token_id == 4 and b.finish_reason is None
    assert not runtime.stats()["waiting"]
    expired, = runtime.advance_batch()
    assert expired.request_id == "c" and expired.finish_reason == "timeout"
    assert runtime.cancel("b", b.attempt_id)
    assert runtime.advance_batch() == () and not runtime.stats()["active_handles"]


def test_pair_partial_failure_releases_both_and_preserves_waiter(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _two_ready(monkeypatch)
    runtime.submit("c", [4], 2, tenant="t")

    def fail(states: list[rt.RequestState]) -> list[int]:
        states[0].cache.append(99)
        raise RuntimeError("after first write")

    monkeypatch.setattr(runtime.decode, "advance_joint", fail)
    with pytest.raises(RuntimeError, match="after first write"):
        runtime.advance_batch()
    assert runtime.stats()["active_handles"] == 0 and runtime.stats()["reserved_tokens"] == 3
    assert drain(runtime) == {"c": [4, 8]}


def test_pair_deadline_after_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = _two_ready(monkeypatch)
    monkeypatch.setattr(rt, "monotonic", lambda: 1.0)
    runtime._requests["b"].deadline = 2.0

    def pair(states: list[rt.RequestState]) -> list[int]:
        values = [runtime.decode.advance(s) for s in states]
        monkeypatch.setattr(rt, "monotonic", lambda: 3.0)
        return values

    monkeypatch.setattr(runtime.decode, "advance_joint", pair)
    a, b = runtime.advance_batch()
    assert b.finish_reason == "timeout" and b.token_id is None and a.token_id == 4
    assert [runtime.advance().token_id for _ in range(5)] == [8, 16, 32, 0, 0]
    assert runtime.next_request is None and runtime.stats()["active_handles"] == 0


def test_batch_benchmark_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_m11 import trial

    runtime = rt.Qwen4Runtime(model(), context_tokens=16)
    prompts = {"a": [1], "b": [2]}
    reference = {"a": {"output_ids": [1, 2, 4]}, "b": {"output_ids": [2, 4, 8]}}
    row, _ = trial(runtime, prompts, 3, batch=False, audit=False, references=reference)
    assert row["scalar_steps"] == 4 and row["paired_steps"] == 0 and row["throughput_tok_s"] > 0
    with pytest.raises(RuntimeError, match="paired execution"):
        trial(runtime, prompts, 3, batch=True, audit=False)
    reference["a"]["output_ids"][2] = 99
    with pytest.raises(RuntimeError, match="ID drift"):
        trial(runtime, prompts, 3, batch=False, audit=False, references=reference)


def test_prefill_budget_and_unpaged_fallback() -> None:
    for invalid in (-1, 1.5, True):
        with pytest.raises(ValueError, match="layer budget"):
            rt.Qwen4Runtime(model(), context_tokens=16, prefill_slice_layers=invalid)
    runtime = rt.Qwen4Runtime(model(), context_tokens=16, prefill_slice_layers=4)
    runtime.submit("a", [1], 5, tenant="A")
    runtime.submit("b", [2], 3, tenant="B")
    assert drain(runtime) == {"a": [1, 2, 4, 8, 16], "b": [2, 4, 8]}
    assert runtime.stats()["prefill_yields"] == 0


def test_m12_trace_crosses_first_token(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_m11 import trial
    from run_m12 import distribution, summarize

    ms = 10**6
    trace = dict(tokens_ns={"a": [n*ms for n in (4, 5, 8, 20, 21)], "b": [15*ms, 21*ms]},
                 prefill=[["b", 0, 0, 40, 0, ms], ["a", 0, 0, 40, ms, 4*ms],
                          ["b", 1, 0, 4, 5*ms, 7*ms], ["b", 1, 4, 40, 8*ms, 15*ms]])
    metrics = summarize(trace)
    assert metrics["contended_prefill_turns"] == metrics["a_decodes_before_b"] == 2
    assert metrics["a_gap_during_prefill"]["p100_ms"] == 12
    assert metrics["turn"]["p95_ms"] == 7 and metrics["tpot_ms"]["a"] == 4.25
    assert distribution(list(range(ms, 101*ms, ms))) == dict(p50_ms=50, p95_ms=95, p99_ms=99, p100_ms=100)

    reference = model()
    monkeypatch.setattr(reference.model.config, "num_hidden_layers", 4, raising=False)
    runtime = rt.Qwen4Runtime(reference, context_tokens=16)
    raw: dict[str, Any] = {}
    trial(runtime, {"a": [1], "b": [2]}, 5, batch=False, audit=False, trace=raw)
    assert [turn[:4] for turn in raw["prefill"]] == [["a", 0, 0, 4], ["b", 0, 0, 4]]
    assert summarize(raw)["a_decodes_before_b"] == 2


@pytest.mark.parametrize("width", [4, 8])
def test_wide_fifo_and_failed_group(width: int, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=32, max_active=width, max_waiting=1,
                              decode_burst=1, wide_decode=True, slice_round=True)
    for i in range(width):
        runtime.submit(str(i), [1], 24, tenant="a", ignore_eos=True)
    while runtime._prefill:
        runtime.advance()
    runtime.submit("next", [3], 1, tenant="b")
    assert not runtime.joint_width()
    monkeypatch.setattr(runtime.decode, "can_batch", lambda states: True)
    assert runtime.joint_width() == width
    order = list(runtime._decode)
    runtime._pending_round = {runtime._requests[key].attempt_id for key in order}
    monkeypatch.setattr(runtime.decode, "advance_joint", lambda states: [runtime.decode.advance(s) for s in states])
    assert [e.request_id for e in runtime.advance_batch()] == order
    assert not runtime._pending_round and list(runtime._decode) == order
    runtime._requests[order[1]].deadline = 0
    assert runtime.joint_width() == 0
    assert runtime.advance_batch()[0].request_id == order[0]
    assert runtime.advance_batch()[0].finish_reason == "timeout"
    assert runtime.next_request == "next" and runtime.advance_batch()[0].finish_reason == "length"
    assert runtime.joint_width() == width-1

    def fail(states: list[rt.RequestState]) -> list[int]:
        runtime.decode.advance(states[0])
        raise RuntimeError("failed group")

    monkeypatch.setattr(runtime.decode, "advance_joint", fail)
    with pytest.raises(RuntimeError, match="failed group"):
        runtime.advance_batch()
    assert not runtime.next_request and not runtime.stats()["active_handles"]


def test_snapshot_removes_cancelled_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=32, max_active=4, decode_burst=1, slice_round=True)
    attempts = {k: runtime.submit(k, [1], 24, tenant="a", ignore_eos=True) for k in "abc"}
    while runtime._prefill:
        runtime.advance()
    runtime.submit("p", [1], 1, tenant="p")
    if runtime.next_request != "p":
        runtime.advance()

    def pause(state: rt.RequestState, *, layer_budget: int) -> None:
        state.partial = object()

    monkeypatch.setattr(runtime.prefill, "advance", pause)
    assert runtime.advance() is None
    order = list(runtime._decode)
    assert runtime._pending_round == set(attempts.values())
    assert runtime.advance().request_id == order[0]
    assert runtime.cancel(order[1], attempts[order[1]])
    runtime.submit(order[1], [3], 1, tenant="other")
    assert runtime.advance().request_id == order[2]
    assert not runtime._pending_round and runtime.next_request == "p"


@pytest.mark.parametrize("mode", ["cancel", "timeout", "error"])
def test_fault_workload(mode: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path
    from random import Random

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    import m12_faults as faults
    from run_m9 import drained

    runtime = rt.Qwen4Runtime(model(), context_tokens=32, max_active=4, max_waiting=4)
    monkeypatch.setattr(faults, "LIMIT", 24)
    monkeypatch.setattr(faults, "make_prompt", lambda *a: [0])
    monkeypatch.setattr(faults, "memory", lambda r: {})
    monkeypatch.setattr(faults, "verify_drain", lambda r, **kw: drained(r))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(runtime.decode, "can_batch", lambda states: True)
    monkeypatch.setattr(faults.BatchedDecode, "step", lambda states: [runtime.decode.advance(s) for s in states])
    monkeypatch.setattr(runtime.decode, "advance_joint", lambda states: faults.BatchedDecode.step(states))
    result = faults.interrupt(runtime, {k: {"output_ids": [0]*24} for k in faults.CASES}, mode, Random(1215))
    assert result["stats"]["admission_rejections"] == 1
    assert len(result["interrupted"]) == (4 if mode == "error" else 1)
    assert all(len(result["tokens_ns"][str(i)]) == 24 for i in range(4, 8))


@pytest.mark.parametrize("width", [4, 8])
def test_one_missing_slot_graphs_are_bounded(width: int, monkeypatch: pytest.MonkeyPatch) -> None:
    class Batch:
        def __init__(self, states: list[rt.RequestState]) -> None:
            self.graphs = {0: None}
            self.caches = [s.cache for s in states]

        def matches(self, states: list[rt.RequestState]) -> bool:
            return all(s.cache is c for s, c in zip(states, self.caches, strict=True))

        def step(self, states: list[rt.RequestState], ids: torch.Tensor) -> torch.Tensor:
            assert [s.slot for s in states] == sorted(s.slot for s in states)
            return torch.nn.functional.one_hot(ids, 64).float()

    monkeypatch.setattr(rt, "BatchedDecode", Batch)
    decode = rt.DecodeExecutor(model())
    monkeypatch.setattr(decode, "can_batch", lambda states: True)
    monkeypatch.setattr(decode, "_prepare", lambda state: state.slot)
    states = [rt.RequestState(str(i), str(i), "t", (0,), 24, cache=object(), slot=i,
                              lease=SimpleNamespace(slot=i)) for i in range(width)]
    for _ in range(2):
        for skip in range(-1, width):
            group = [s for s in reversed(states) if s.slot != skip]
            assert decode.advance_joint(group) == [s.slot for s in group]
        assert decode.wide_captures == width+1 == len(decode.batches)
    decode.discard(0)
    assert set(decode.batches) == {tuple(range(1, width))}
    states[1].cache = object()
    decode.advance_joint(states[1:])
    assert decode.wide_captures == width+2


@pytest.mark.parametrize("width", range(2, 9))
def test_adaptive_prefix_and_snapshot(width: int, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=32, max_active=8, decode_burst=1,
                              adaptive_decode=True, slice_round=True)
    for i in range(8):
        runtime.submit(str(i), [1], 24, tenant="a", ignore_eos=True)
    while runtime._prefill:
        runtime.advance()
    order = list(runtime._decode)
    stop = order[width] if width < 8 else None
    monkeypatch.setattr(runtime.decode, "can_batch", lambda states: all(s.request_id != stop for s in states))
    monkeypatch.setattr(runtime.decode, "advance_joint", lambda states: [runtime.decode.advance(s) for s in states])
    runtime._pending_round = {runtime._requests[k].attempt_id for k in order}
    assert runtime.joint_width() == width
    assert [e.request_id for e in runtime.advance_batch()] == order[:width]
    assert list(runtime._decode) == order[width:]+order[:width]
    assert runtime._pending_round == {runtime._requests[k].attempt_id for k in order[width:]}
    if stop is not None:
        assert not runtime.joint_width()
        assert runtime.advance_batch()[0].request_id == stop
        left = 7-width
        if left:
            assert [e.request_id for e in runtime.advance_batch()] == order[width+1:]
    assert not runtime._pending_round
    assert list(runtime._decode) == order


def test_adaptive_failed_prefix_preserves_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = rt.Qwen4Runtime(model(), context_tokens=32, max_active=8, adaptive_decode=True)
    for i in range(6):
        runtime.submit(str(i), [1], 24, tenant="a", ignore_eos=True)
    while runtime._prefill:
        runtime.advance()
    order = list(runtime._decode)
    runtime._requests[order[3]].deadline = 0
    monkeypatch.setattr(runtime.decode, "can_batch", lambda states: True)
    assert runtime.joint_width() == 3

    def fail(states: list[rt.RequestState]) -> list[int]:
        runtime.decode.advance(states[0])
        raise RuntimeError("aborted prefix")

    monkeypatch.setattr(runtime.decode, "advance_joint", fail)
    with pytest.raises(RuntimeError, match="aborted prefix"):
        runtime.advance_batch()
    assert list(runtime._decode) == order[3:]
    assert runtime.advance_batch()[0].finish_reason == "timeout"
    assert runtime.joint_width() == 2
    next_index = {key: len(runtime._requests[key].output) for key in order[4:]}
    while runtime.next_request:
        event = runtime.advance()
        assert event and event.token_index == next_index[event.request_id]
        next_index[event.request_id] += 1
    assert set(next_index.values()) == {24}
    assert not runtime.stats()["active_handles"]


def test_adaptive_graph_limit_and_pair_accounting(monkeypatch: pytest.MonkeyPatch) -> None:
    class Batch:
        def __init__(self, states: list[rt.RequestState]) -> None:
            self.graphs = {0: None}

        def matches(self, states: list[rt.RequestState]) -> bool:
            return True

        def step(self, states: list[rt.RequestState], ids: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.one_hot(ids, 64).float()

    monkeypatch.setattr(rt, "BatchedDecode", Batch)
    executor = rt.DecodeExecutor(model(), multi_slot=True)
    monkeypatch.setattr(executor, "GROUP_LIMIT", 2)
    monkeypatch.setattr(executor, "can_batch", lambda states: True)
    monkeypatch.setattr(executor, "_prepare", lambda state: state.slot)
    states = [rt.RequestState(str(i), str(i), "t", (0,), 24, cache=object(), slot=i,
                              lease=SimpleNamespace(slot=i)) for i in range(4)]
    for i in (1, 2, 1, 3):
        assert executor.advance_joint([states[i], states[0]]) == [i, 0]
    assert list(executor.batches) == [(0, 1), (0, 3)]
    assert executor.evictions == 1 and executor.wide_captures == 3
    assert executor.wide_rows == 8 and executor.pair_steps == 0
    executor.discard(0)
    assert not executor.batches


def test_graph_warmup_scoped_to_executor_and_width(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, bool, Any]] = []

    class Batch:
        def __init__(self, states: list[rt.RequestState], *, capture_stream: Any, warmed: bool) -> None:
            calls.append((len(states), warmed, capture_stream))

        def matches(self, states: list[rt.RequestState]) -> bool:
            return True

        def step(self, states: list[rt.RequestState], ids: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.one_hot(ids, 64).float()

    monkeypatch.setattr(rt, "BatchedDecode", Batch)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: object())
    executor = rt.DecodeExecutor(model(), multi_slot=True, reuse_graph_warmup=True)
    monkeypatch.setattr(executor, "GROUP_LIMIT", 2)
    monkeypatch.setattr(executor, "can_batch", lambda states: True)
    monkeypatch.setattr(executor, "_prepare", lambda state: state.slot)
    states = [rt.RequestState(str(i), str(i), "t", (0,), 24, cache=object(), slot=i,
                              lease=SimpleNamespace(slot=i)) for i in range(4)]
    for ids in ((0, 1), (2, 3), (0, 1, 2), (0, 1), (0, 1)):
        assert executor.advance_joint([states[i] for i in ids]) == list(ids)
    assert [c[:2] for c in calls] == [(2, False), (2, True), (3, False), (2, True)]
    assert len({c[2] for c in calls}) == 1
    assert executor.warmup_reuses == executor.evictions == 2
    executor.discard(0)
    assert not executor.warmed_widths
    executor.advance_joint(states[:2])
    assert not calls[-1][1]
