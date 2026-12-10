"""Shared Runtime regressions with a deterministic tiny Qwen2 model."""

from collections import defaultdict
from typing import Any

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.modeling_outputs import CausalLMOutputWithPast

from mini_pd_engine.engine import generate
from mini_pd_engine import executor as executor_module
from mini_pd_engine.executor import CapacityError, SharedExecutor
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


def assert_idle(executor: SharedExecutor) -> None:
    assert executor.step() is None
    stats = executor.stats()
    assert stats.active_requests == stats.active_caches == stats.reserved_kv_bytes == 0
    assert stats.network_kv_bytes == 0


def test_decode_burst_preserves_prefill_progress_and_matches_sequential_generation(
    model: Qwen2ForCausalLM, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompts = [torch.tensor([[1, 5, 7]]), torch.tensor([[1, 4]])]
    expected = [
        generate(model, prompt, max_new_tokens=4, eos_token_ids=()).token_ids
        for prompt in prompts
    ]
    executor = SharedExecutor(model, max_decode_burst=2)
    request_ids = [
        executor.submit(prompt, max_new_tokens=4, eos_token_ids=()) for prompt in prompts
    ]
    first, second = request_ids
    assert first != second

    model_ids: set[int] = set()
    cache_positions: list[list[int]] = []
    prefill_storage: dict[int, tuple[int, tuple[int, ...]]] = {}
    first_decode_storage: dict[int, tuple[int, tuple[int, ...]]] = {}

    def capture_forward(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        model_ids.add(id(module))
        positions = kwargs["cache_position"].flatten().tolist()
        cache_positions.append(positions)

    def capture_prefill_storage(
        module: torch.nn.Module,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        output: CausalLMOutputWithPast,
    ) -> None:
        cache = output.past_key_values
        assert isinstance(cache, PagedCache)
        prefill_storage[id(cache)] = (cache.pool._layer(0).data_ptr(), cache.block_table)

    real_decode = executor_module.paged_decode_step

    def capture_decode(
        loaded: Qwen2ForCausalLM, inputs: torch.Tensor, cache: PagedCache, start: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        model_ids.add(id(loaded))
        cache_positions.append([start])
        first_decode_storage.setdefault(id(cache), (cache.pool._layer(0).data_ptr(), cache.block_table))
        return real_decode(loaded, inputs, cache, start)

    monkeypatch.setattr(executor_module, "paged_decode_step", capture_decode)

    actual: dict[str, list[int]] = defaultdict(list)
    finishes: list[str] = []
    order: list[str] = []
    with (
        model.register_forward_pre_hook(capture_forward, with_kwargs=True),
        model.register_forward_hook(capture_prefill_storage, with_kwargs=True),
    ):
        while (event := executor.step()) is not None:
            order.append(event.request_id)
            actual[event.request_id].append(event.token_id)
            assert event.token_index == len(actual[event.request_id])
            if event.finish_reason is not None:
                assert event.finish_reason == "length"
                finishes.append(event.request_id)
    assert order[:4] == [first, first, first, second]
    assert cache_positions[:4] == [[0, 1, 2], [3], [4], [0, 1]]
    assert model_ids == {id(model)}
    assert len(prefill_storage) == 2
    assert first_decode_storage == prefill_storage
    assert [tuple(actual[key]) for key in request_ids] == expected
    assert sorted(finishes) == sorted(request_ids)

    stats = executor.stats()
    assert (stats.prefill_steps, stats.decode_steps, stats.handoffs) == (2, 6, 2)
    assert_idle(executor)


@pytest.mark.parametrize(
    ("forced_token", "limit", "stop_sequence", "finish", "decode_steps"),
    [
        (2, 4, (), "stop", 0),
        (3, 1, (), "stop", 0),
        (7, 1, (), "length", 0),
        (7, 4, (7,), "stop", 0),
        (7, 4, (7, 7), "stop", 1),
    ],
)
@pytest.mark.parametrize("eager_first_token", [False, True])
def test_termination_releases_cache(
    model: Qwen2ForCausalLM,
    forced_token: int,
    limit: int,
    stop_sequence: tuple[int, ...],
    finish: str,
    decode_steps: int,
    eager_first_token: bool,
) -> None:
    def force_token(module: torch.nn.Module, args: tuple[Any, ...], output: torch.Tensor) -> None:
        output.zero_()
        output[..., forced_token] = 1

    executor = SharedExecutor(model, eager_first_token=eager_first_token)
    request_id = executor.submit(
        torch.tensor([[1, 5]]),
        max_new_tokens=limit,
        eos_token_ids=(2, 3),
        stop_on=(lambda tokens: tokens == stop_sequence) if stop_sequence else None,
    )
    events = []
    with model.lm_head.register_forward_hook(force_token):
        while (event := executor.step()) is not None:
            events.append(event)

    assert len(events) == decode_steps + 1
    assert all(event.request_id == request_id and event.token_id == forced_token for event in events)
    assert [event.finish_reason for event in events] == [None] * decode_steps + [finish]
    stats = executor.stats()
    assert (stats.prefill_steps, stats.decode_steps, stats.handoffs) == (
        1,
        decode_steps,
        int(decode_steps > 0),
    )
    assert_idle(executor)


def test_cancel_removes_queued_and_decode_work(model: Qwen2ForCausalLM) -> None:
    executor = SharedExecutor(model)
    prompt = torch.tensor([[1, 5]])
    first = executor.submit(prompt, max_new_tokens=4, eos_token_ids=())
    second = executor.submit(prompt, max_new_tokens=4, eos_token_ids=())

    assert executor.cancel(second)
    assert not executor.cancel(second)
    event = executor.step()
    assert event is not None and event.request_id == first and event.finish_reason is None
    assert executor.stats().active_caches == 1
    assert executor.cancel(first)
    assert_idle(executor)
    assert executor.stats().decode_steps == 0


def test_failed_decode_releases_its_own_cache_and_reservation(model: Qwen2ForCausalLM) -> None:
    executor = SharedExecutor(model)
    prompt = torch.tensor([[1, 5]])
    first = executor.submit(prompt, max_new_tokens=4, eos_token_ids=())
    second = executor.submit(prompt, max_new_tokens=1, eos_token_ids=())
    event = executor.step()
    assert event is not None and event.request_id == first

    def fail_forward(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        raise RuntimeError("injected decode failure")

    with model.lm_head.register_forward_pre_hook(fail_forward), pytest.raises(
        RuntimeError, match="injected decode failure"
    ):
        executor.step()
    assert executor.stats().active_caches == 0
    assert executor.stats().active_requests == 1
    event = executor.step()
    assert event is not None and event.request_id == second and event.finish_reason == "length"
    assert_idle(executor)


@pytest.mark.parametrize("limit", ["requests", "kv"])
def test_admission_returns_capacity_after_cancel(
    model: Qwen2ForCausalLM, limit: str
) -> None:
    prompt = torch.tensor([[1, 5]])
    if limit == "requests":
        executor = SharedExecutor(model, max_active_requests=1, kv_block_size=1)
    else:
        # Two FP32 K/V vectors of head_dim=8 per token, three reserved tokens.
        executor = SharedExecutor(model, cache_budget_bytes=2 * 8 * 4 * 3, kv_block_size=1)

    first = executor.submit(prompt, max_new_tokens=1, eos_token_ids=())
    before = executor.stats()
    assert before.reserved_kv_bytes == 2 * 8 * 4 * 3
    with pytest.raises(CapacityError):
        executor.submit(prompt, max_new_tokens=1, eos_token_ids=())
    assert executor.stats() == before

    assert executor.cancel(first)
    second = executor.submit(prompt, max_new_tokens=1, eos_token_ids=())
    event = executor.step()
    assert event is not None and event.request_id == second and event.finish_reason == "length"
    assert_idle(executor)


def test_eager_first_token_can_be_cancelled_before_handoff(model: Qwen2ForCausalLM) -> None:
    executor = SharedExecutor(model, eager_first_token=True)
    request_id = executor.submit(torch.tensor([[1, 5]]), max_new_tokens=4, eos_token_ids=())
    event = executor.step()
    assert event is not None and event.token_index == 1 and event.finish_reason is None
    assert executor.stats().handoffs == 0
    assert executor.cancel(request_id)
    assert_idle(executor)
