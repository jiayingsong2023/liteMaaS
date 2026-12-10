"""M6 scheduling and chunked Prefill regressions with a seeded CPU Qwen2."""

from typing import Any

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from mini_pd_engine import executor as executor_module
from mini_pd_engine.engine import generate
from mini_pd_engine.executor import CapacityError, SharedExecutor, TokenEvent
from mini_pd_engine.paged_cache import PagedCache


@pytest.fixture
def model() -> Qwen2ForCausalLM:
    config = Qwen2Config(
        vocab_size=41,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return Qwen2ForCausalLM(config).eval()


def drain(executor: SharedExecutor) -> list[TokenEvent]:
    events: list[TokenEvent] = []
    for _ in range(64):
        if not executor.stats().active_requests:
            return events
        event = executor.advance()
        if event is not None:
            events.append(event)
    pytest.fail("active requests did not reach a terminal state")


def assert_idle(executor: SharedExecutor) -> None:
    stats = executor.stats()
    assert (stats.active_requests, stats.active_caches, stats.reserved_kv_bytes) == (0, 0, 0)
    assert executor.step() is None


def test_chunked_prefill_reuses_kv_with_correct_positions_and_matches_unchunked(
    model: Qwen2ForCausalLM, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = torch.tensor([[1, 5, 7, 9, 11, 13, 15]])
    reference_logits: list[torch.Tensor] = []
    observed_logits: list[torch.Tensor] = []
    positions: list[list[int]] = []
    mask_lengths: list[int] = []
    cache_ids: list[int] = []
    cache_lengths: list[int] = []

    def record_reference(index: int, logits: torch.Tensor) -> None:
        assert index == len(reference_logits)
        reference_logits.append(logits.detach().clone())

    def record_output(index: int, logits: torch.Tensor) -> None:
        assert index == len(observed_logits)
        observed_logits.append(logits.detach().clone())

    def observe_prefill(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any],
        output: BaseModelOutputWithPast,
    ) -> None:
        positions.append(kwargs["cache_position"].flatten().tolist())
        mask_lengths.append(kwargs["attention_mask"].shape[-1])
        cache_ids.append(id(output.past_key_values))
        cache_lengths.append(int(output.past_key_values.get_seq_length()))

    real_decode = executor_module.paged_decode_step

    def observe_decode(
        loaded: Qwen2ForCausalLM, inputs: torch.Tensor, cache: PagedCache, start: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert inputs.shape == (1, 1)
        assert start == cache.get_seq_length()
        positions.append([start])
        cache_ids.append(id(cache))
        result = real_decode(loaded, inputs, cache, start)
        cache_lengths.append(int(cache.get_seq_length()))
        return result

    expected = generate(
        model, prompt, max_new_tokens=4, eos_token_ids=(), on_logits=record_reference,
    )
    monkeypatch.setattr(executor_module, "paged_decode_step", observe_decode)
    executor = SharedExecutor(model, prefill_chunk_tokens=3, token_budget=2)
    request_id = executor.submit(prompt, max_new_tokens=4, eos_token_ids=(), on_logits=record_output)
    with model.model.register_forward_hook(observe_prefill, with_kwargs=True):
        for done_slices in range(1, 4):
            assert executor.advance() is None
            stats = executor.stats()
            assert (stats.prefill_chunks, stats.prefill_steps) == (done_slices, 0)
            assert stats.active_requests == 1
            assert observed_logits == []
        remaining = drain(executor)

    assert [event.request_id for event in remaining] == [request_id] * 4
    assert [event.token_index for event in remaining] == [1, 2, 3, 4]
    assert tuple(event.token_id for event in remaining) == expected.token_ids
    assert remaining[-1].finish_reason == expected.finish_reason
    assert positions == [[0, 1], [2, 3], [4, 5], [6], [7], [8], [9]]
    assert mask_lengths == [2, 4, 6, 7]
    assert cache_lengths == [2, 4, 6, 7, 8, 9, 10]
    assert len(set(cache_ids)) == 1
    for observed, reference in zip(observed_logits, reference_logits, strict=True):
        torch.testing.assert_close(observed, reference, rtol=1e-5, atol=1e-6)
    stats = executor.stats()
    assert (stats.prefill_chunks, stats.prefill_steps, stats.decode_steps, stats.handoffs) == (
        4, 1, 3, 1,
    )
    assert_idle(executor)


def test_prefill_chunks_rotate_and_emit_first_token_only_at_end(model: Qwen2ForCausalLM) -> None:
    executor = SharedExecutor(model, prefill_chunk_tokens=2)
    first = executor.submit(torch.tensor([[1, 5, 7, 9, 11]]), max_new_tokens=1, eos_token_ids=(2,))
    second = executor.submit(torch.tensor([[3, 6, 8, 10, 12]]), max_new_tokens=1, eos_token_ids=(2,))
    forwards: list[tuple[int, ...]] = []
    projections = 0

    def observe_slice(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        forwards.append(tuple(kwargs["input_ids"].flatten().tolist()))

    def force_output(
        module: torch.nn.Module, args: tuple[Any, ...], output: CausalLMOutputWithPast
    ) -> None:
        output.logits.zero_()
        output.logits[..., 4] = 1

    def count_projection(
        module: torch.nn.Module, args: tuple[Any, ...], output: torch.Tensor
    ) -> None:
        nonlocal projections
        projections += 1

    with (
        model.model.register_forward_pre_hook(observe_slice, with_kwargs=True),
        model.lm_head.register_forward_hook(count_projection),
        model.register_forward_hook(force_output),
    ):
        events = drain(executor)
    assert projections == 2
    assert forwards == [(1, 5), (3, 6), (7, 9), (8, 10), (11,), (12,)]
    assert [(event.request_id, event.token_id, event.finish_reason) for event in events] == [
        (first, 4, "length"), (second, 4, "length"),
    ]
    stats = executor.stats()
    assert (stats.prefill_chunks, stats.prefill_steps, stats.decode_steps, stats.handoffs) == (
        6, 2, 0, 0,
    )
    assert_idle(executor)


@pytest.mark.parametrize(("burst", "budget", "expected_decodes"), [(5, 2, 2), (1, 3, 1)])
def test_waiting_prefill_gets_turn_after_bounded_decode_burst(
    model: Qwen2ForCausalLM, burst: int, budget: int, expected_decodes: int,
) -> None:
    executor = SharedExecutor(model, prefill_chunk_tokens=4, token_budget=budget, max_decode_burst=burst)
    short = executor.submit(torch.tensor([[1]]), max_new_tokens=5, eos_token_ids=())
    long = executor.submit(torch.tensor([[3, 5, 7, 9, 11]]), max_new_tokens=3, eos_token_ids=())

    event = executor.advance()
    assert event is not None and event.request_id == short and event.token_index == 1
    for index in range(2, 2 + expected_decodes):
        event = executor.advance()
        assert event is not None and event.request_id == short and event.token_index == index

    assert executor.advance() is None
    stats = executor.stats()
    assert (stats.prefill_chunks, stats.prefill_steps, stats.decode_steps) == (2, 1, expected_decodes)
    events = drain(executor)
    assert [event.token_index for event in events if event.request_id == long] == [1, 2, 3]
    assert sorted(event.request_id for event in events if event.finish_reason) == sorted([short, long])
    assert_idle(executor)


def test_cancel_partial_prefill_releases_its_full_reservation(model: Qwen2ForCausalLM) -> None:
    prompt = torch.tensor([[1, 5, 7, 9, 11]])
    cost = 8 * 2 * 4 * (prompt.shape[1] + 2)
    executor = SharedExecutor(model, prefill_chunk_tokens=2, cache_budget_bytes=cost, kv_block_size=1)
    first = executor.submit(prompt, max_new_tokens=2, eos_token_ids=())
    assert executor.advance() is None
    stats = executor.stats()
    assert (stats.active_requests, stats.active_caches, stats.reserved_kv_bytes) == (1, 1, cost)
    assert (stats.prefill_chunks, stats.prefill_steps, stats.handoffs) == (1, 0, 0)

    with pytest.raises(CapacityError):
        executor.submit(prompt, max_new_tokens=2, eos_token_ids=())
    assert executor.stats() == stats
    assert executor.cancel(first)
    assert not executor.cancel(first)
    assert_idle(executor)

    second = executor.submit(prompt, max_new_tokens=2, eos_token_ids=())
    events = drain(executor)
    assert [(e.request_id, e.token_index) for e in events] == [(second, 1), (second, 2)]
    assert_idle(executor)


def test_failed_partial_prefill_leaves_other_queued_work_intact(model: Qwen2ForCausalLM) -> None:
    executor = SharedExecutor(model, prefill_chunk_tokens=2, kv_block_size=1)
    first = executor.submit(torch.tensor([[1, 5, 7, 9, 11]]), max_new_tokens=2, eos_token_ids=())
    assert executor.advance() is None
    # Queue the second request after the first rotates so the failure always happens next.
    second = executor.submit(torch.tensor([[3, 6]]), max_new_tokens=1, eos_token_ids=())

    def fail_after_forward(module: torch.nn.Module, args: tuple[Any, ...], output: object) -> None:
        raise RuntimeError("injected partial prefill failure")

    with model.model.register_forward_hook(fail_after_forward), pytest.raises(
        RuntimeError, match="injected partial prefill failure",
    ):
        executor.advance()
    stats = executor.stats()
    assert (stats.active_requests, stats.active_caches) == (1, 0)
    assert (stats.prefill_chunks, stats.prefill_steps, stats.handoffs) == (1, 0, 0)
    assert stats.reserved_kv_bytes == 3 * executor.kv_bytes_per_token
    assert not executor.cancel(first)

    events = drain(executor)
    assert [(event.request_id, event.token_index, event.finish_reason) for event in events] == [
        (second, 1, "length"),
    ]
    assert_idle(executor)


def test_step_preserves_next_token_contract_with_chunking(model: Qwen2ForCausalLM) -> None:
    executor = SharedExecutor(model, prefill_chunk_tokens=2)
    request = executor.submit(torch.tensor([[1, 5, 7, 9, 11]]), max_new_tokens=1, eos_token_ids=())
    assert executor.has_work()
    event = executor.step()
    assert event is not None and event.request_id == request
    assert event.token_index == 1 and event.finish_reason == "length"
    assert executor.stats().prefill_chunks == 3
    assert not executor.has_work()
    assert_idle(executor)
