"""Block allocator, paged KV boundaries, and runtime parity regressions."""

import random
from math import ceil
from typing import Any

import pytest
import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from mini_pd_engine.cache import CacheManager
from mini_pd_engine.engine import LogitsCallback
from mini_pd_engine.executor import CapacityError, SharedExecutor
from mini_pd_engine.paged_cache import BlockPool, PagedCache


def make_pool(capacity: int, block_size: int = 4) -> BlockPool:
    return BlockPool(
        capacity=capacity, block_size=block_size, num_layers=2, num_kv_heads=2,
        head_dim=3, dtype=torch.float32, device=torch.device("cpu"),
    )


def tensor_pair(length: int, marker: int) -> tuple[torch.Tensor, torch.Tensor]:
    keys = torch.arange(6 * length, dtype=torch.float32).reshape(1, 2, length, 3) + marker
    return keys, -keys - 1


def test_seeded_allocate_release_never_aliases_live_blocks_or_leaks_capacity() -> None:
    rng = random.Random(137)
    capacity, block_size = 13, 4
    pool = make_pool(capacity, block_size)
    live: list[tuple[PagedCache, int]] = []
    refusals = 0

    for operation in range(250):
        if live and rng.random() < 0.45:
            cache, _ = live.pop(rng.randrange(len(live)))
            cache.close()
            cache.close()
        else:
            max_tokens = rng.randrange(1, 13)
            count = ceil(max_tokens / block_size)
            if count > pool.free_blocks:
                before = pool.free_blocks
                with pytest.raises(BufferError):
                    PagedCache(pool, max_tokens)
                assert pool.free_blocks == before
                refusals += 1
            else:
                cache = PagedCache(pool, max_tokens)
                assert len(cache.block_table) == count
                marker = operation * 100
                keys, values = tensor_pair(1, marker)
                cache.update(keys, values, 0)
                live.append((cache, marker))

        blocks = [block for cache, _ in live for block in cache.block_table]
        assert len(blocks) == len(set(blocks))
        assert pool.free_blocks + len(blocks) == capacity
        if live:
            cache, marker = rng.choice(live)
            assert cache.read_slice(0, 0, 0, 0, 1)[0, 0, 0, 0].item() == marker

    assert refusals > 0
    for cache, _ in live:
        cache.close()
    assert pool.free_blocks == capacity


def test_fragmented_table_preserves_kv_ranges_and_closed_handle_is_invalid() -> None:
    pool = make_pool(6, 3)
    holders = [PagedCache(pool, 3) for _ in range(6)]
    holders.sort(key=lambda cache: cache.block_table[0])
    free_ids = {cache.block_table[0] for cache in holders[::2]}
    for cache in holders[::2]:
        cache.close()

    fragmented = PagedCache(pool, 7)
    assert set(fragmented.block_table) == free_ids
    assert pool.free_blocks == 0

    for layer in range(2):
        keys, values = tensor_pair(7, layer * 100)
        for start, stop in ((0, 2), (2, 5), (5, 7)):
            gathered_keys, gathered_values = fragmented.update(
                keys[:, :, start:stop], values[:, :, start:stop], layer,
            )
            assert torch.equal(gathered_keys, keys[:, :, :stop])
            assert torch.equal(gathered_values, values[:, :, :stop])
        for head in range(2):
            for kind, expected in enumerate((keys, values)):
                section = fragmented.read_slice(layer, kind, head, 1, 7)
                assert section.shape == (1, 1, 6, 3)
                assert torch.equal(section, expected[:, head : head + 1, 1:7])

    before = fragmented.read_slice(0, 0, 0, 0, 7).clone()
    for selector in ((2, 0, 0, 0, 1), (0, 2, 0, 0, 1), (0, 0, 2, 0, 1),
                     (0, 0, 0, -1, 1), (0, 0, 0, 0, 8)):
        with pytest.raises(ValueError):
            fragmented.read_slice(*selector)
    extra_key, extra_value = tensor_pair(1, 300)
    with pytest.raises(ValueError):
        fragmented.update(extra_key, extra_value, 0)
    assert torch.equal(fragmented.read_slice(0, 0, 0, 0, 7), before)
    assert pool.free_blocks == 0

    fragmented.close()
    successor = PagedCache(pool, 7)
    assert set(successor.block_table) == free_ids
    successor.update(extra_key, extra_value, 0)
    with pytest.raises(ValueError):
        fragmented.read_slice(0, 0, 0, 0, 1)
    with pytest.raises(ValueError):
        fragmented.update(extra_key, extra_value, 0)
    fragmented.close()
    assert pool.free_blocks == 0
    assert torch.equal(successor.read_slice(0, 0, 0, 0, 1), extra_key[:, :1])

    successor.close()
    for cache in holders[1::2]:
        cache.close()
    assert pool.free_blocks == 6


def test_only_current_cache_reference_can_release_paged_storage() -> None:
    pool = make_pool(2)
    cache = PagedCache(pool, 5)
    keys, values = tensor_pair(2, 7)
    cache.update(keys, values, 0)
    manager = CacheManager("shared")
    source = manager.store("request", "attempt", cache)
    destination = manager.handoff(source, transfer_id="handoff")
    assert manager.get(destination, owner="decode") is cache
    with pytest.raises(ValueError, match="stale"):
        manager.release(source)
    assert pool.free_blocks == 0

    manager.release(destination)
    assert pool.free_blocks == 2
    assert manager.active_count == 0
    with pytest.raises(ValueError):
        cache.read_slice(0, 0, 0, 0, 1)


@pytest.fixture
def model() -> Qwen2ForCausalLM:
    config = Qwen2Config(
        vocab_size=41, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=32,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return Qwen2ForCausalLM(config).eval()


def test_paged_chunked_requests_match_contiguous_tokens_and_logits(model: Qwen2ForCausalLM) -> None:
    prompts = (torch.tensor([[1, 5, 7, 9, 11, 13, 15]]), torch.tensor([[3, 6, 8, 10, 12, 14]]))
    expected = []
    actual_logits: list[list[torch.Tensor]] = [[], []]

    def record(target: list[torch.Tensor]) -> LogitsCallback:
        def callback(index: int, logits: torch.Tensor) -> None:
            assert index == len(target)
            target.append(logits.detach().clone())

        return callback

    for prompt in prompts:
        expected.append(model.generate(
            prompt, attention_mask=torch.ones_like(prompt),
            generation_config=GenerationConfig(
                max_new_tokens=5, do_sample=False, eos_token_id=None,
                return_dict_in_generate=True, output_logits=True,
            ),
        ))

    executor = SharedExecutor(model, kv_block_size=3, prefill_chunk_tokens=2, token_budget=2)
    free_at_start = executor.free_kv_blocks
    assert free_at_start is not None
    ids = [
        executor.submit(prompt, max_new_tokens=5, eos_token_ids=(), on_logits=record(logits))
        for prompt, logits in zip(prompts, actual_logits, strict=True)
    ]
    tokens: dict[str, list[int]] = {request_id: [] for request_id in ids}
    finishes: dict[str, str] = {}

    while (event := executor.step()) is not None:
        tokens[event.request_id].append(event.token_id)
        if event.finish_reason is not None:
            finishes[event.request_id] = event.finish_reason

    for index, request_id in enumerate(ids):
        assert tokens[request_id] == expected[index].sequences[0, prompts[index].shape[1]:].tolist()
        assert finishes[request_id] == "length"
        for observed, reference in zip(actual_logits[index], expected[index].logits, strict=True):
            torch.testing.assert_close(observed, reference, rtol=1e-5, atol=1e-6)
    stats = executor.stats()
    assert (stats.prefill_chunks, stats.prefill_steps, stats.decode_steps) == (7, 2, 8)
    assert (stats.active_requests, stats.active_caches, stats.reserved_kv_bytes) == (0, 0, 0)
    assert executor.free_kv_blocks == free_at_start


@pytest.mark.parametrize("termination", ["complete", "cancel", "failure"])
def test_runtime_rounds_admission_and_recovers_blocks_after_termination(
    model: Qwen2ForCausalLM, termination: str,
) -> None:
    block_size = 4
    bytes_per_token = 2 * 2 * 1 * 8 * torch.float32.itemsize
    executor = SharedExecutor(
        model, kv_block_size=block_size, prefill_chunk_tokens=2,
        cache_budget_bytes=3 * block_size * bytes_per_token,
    )
    prompt = torch.tensor([[1, 5, 7, 9, 11]])
    first = executor.submit(prompt, max_new_tokens=2, eos_token_ids=())
    assert executor.advance() is None
    assert executor.free_kv_blocks == 1

    with pytest.raises(CapacityError):
        executor.submit(torch.tensor([[3, 6, 8]]), max_new_tokens=2, eos_token_ids=())
    assert executor.stats().active_requests == 1
    assert executor.stats().reserved_kv_bytes == 2 * block_size * bytes_per_token

    if termination == "complete":
        first_token = executor.step()
        final_token = executor.step()
        assert first_token is not None and first_token.token_index == 1
        assert final_token is not None and final_token.finish_reason == "length"
    elif termination == "cancel":
        assert executor.cancel(first)
    else:
        def fail_forward(module: torch.nn.Module, args: tuple[Any, ...], output: object) -> None:
            raise RuntimeError("injected paged prefill failure")

        with model.model.register_forward_hook(fail_forward), pytest.raises(
            RuntimeError, match="injected paged prefill failure",
        ):
            executor.advance()

    assert executor.step() is None
    stats = executor.stats()
    assert (stats.active_requests, stats.active_caches, stats.reserved_kv_bytes) == (0, 0, 0)
    assert executor.free_kv_blocks == 3
