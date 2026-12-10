import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from mini_pd_engine.executor import SharedExecutor
from mini_pd_engine.paged_attention import paged_decode
from mini_pd_engine.paged_cache import PagedCache


rocm = pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm")


@rocm
@pytest.mark.parametrize("length", [1, 15, 16, 17, 31, 32, 33, 1024, 3969, 4096])
def test_paged_decode_matches_logical_fp32_reference(length: int) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(137)
    pages = (length + 15) // 16
    capacity = 2 * pages + 3
    storage = torch.full((2, 2, capacity, 16, 64), torch.nan, dtype=torch.bfloat16, device=device)
    table = torch.arange(1, 2 * pages, 2, dtype=torch.int32, device=device).flip((0,))
    query = torch.randn((1, 64, 1, 14), generator=generator, device=device).to(torch.bfloat16).transpose(1, 3)
    logical = torch.randn((2, 2, length, 64), generator=generator, device=device).to(torch.bfloat16)
    padded = torch.nn.functional.pad(logical, (0, 0, 0, 16 * pages - length), value=torch.nan)
    storage.index_copy_(2, table.long(), padded.reshape(2, 2, pages, 16, 64))

    keys, values = (plane.float().repeat_interleave(7, dim=0) for plane in logical)
    scale = 1 / 8
    scores = (keys * query[0, :, 0].float()[:, None]).sum(-1) * scale
    expected = (scores.softmax(-1)[..., None] * values).sum(-2).to(torch.bfloat16)
    actual = paged_decode(query, storage, table, length, scale)[0, 0]
    assert torch.isfinite(actual).all()
    if length == 1:
        assert torch.equal(actual, expected)
    else:
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=0.01)


@rocm
def test_paged_decode_rejects_empty_and_unreserved_context() -> None:
    q = torch.zeros((1, 14, 1, 64), dtype=torch.bfloat16, device="cuda")
    storage = torch.zeros((2, 2, 3, 16, 64), dtype=q.dtype, device=q.device)
    table = torch.tensor([1], device=q.device)
    for length in (0, 17, 4097):
        with pytest.raises(ValueError, match="KV length"):
            paged_decode(q, storage, table, length, 1 / 8)


def test_native_decode_requires_compatible_model_and_device() -> None:
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=49, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
        num_hidden_layers=1, intermediate_size=64,
    ))
    with pytest.raises(ValueError, match="paged Decode requires"):
        SharedExecutor(model, kv_block_size=16, paged_decode=True)


@rocm
def test_executor_prefills_with_sdpa_then_decodes_without_gather(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Qwen2Config(
        vocab_size=49, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
        num_hidden_layers=2, intermediate_size=64, max_position_embeddings=64,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(137)
        model = Qwen2ForCausalLM(config).to("cuda", dtype=torch.bfloat16).eval()
    ids = torch.arange(1, 18, device="cuda").unsqueeze(0)
    reference = SharedExecutor(model, kv_block_size=16, prefill_chunk_tokens=8)
    expected_logits: list[torch.Tensor] = []
    reference.submit(
        ids, max_new_tokens=4, eos_token_ids=(), on_logits=lambda _, logits: expected_logits.append(logits),
    )
    expected = [event.token_id for event in iter(reference.step, None)]
    assert reference.stats().paged_decode_steps == 0

    native = SharedExecutor(model, kv_block_size=16, prefill_chunk_tokens=8, paged_decode=True)
    actual_logits: list[torch.Tensor] = []
    native.submit(ids, max_new_tokens=4, eos_token_ids=(), on_logits=lambda _, logits: actual_logits.append(logits))
    first = native.step()
    assert first is not None and native.stats().paged_decode_steps == 0
    assert native.stats().prefill_chunks == 3

    def unexpected_gather(cache: PagedCache, layer: int, length: int) -> tuple[torch.Tensor, torch.Tensor]:
        pytest.fail("the direct Decode path gathered a contiguous KV tensor")

    monkeypatch.setattr(PagedCache, "_gather", unexpected_gather)
    rest = list(iter(native.step, None))
    assert [first.token_id, *(event.token_id for event in rest)] == expected
    assert rest[-1].finish_reason == "length"
    assert native.stats().paged_decode_steps == 3
    assert native.stats().active_caches == 0
    assert native.free_kv_blocks == reference.free_kv_blocks
    for actual, expected_step in zip(actual_logits, expected_logits, strict=True):
        torch.testing.assert_close(actual, expected_step, rtol=0.01, atol=0.01)
