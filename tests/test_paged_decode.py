import pytest
import torch
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

from mini_pd_engine.executor import SharedExecutor
from mini_pd_engine.paged_attention import paged_decode
from mini_pd_engine.paged_cache import PagedCache


rocm = pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm")


@rocm
@pytest.mark.parametrize("length,page_size", [
    (1, 16), (15, 16), (16, 16), (17, 16), (31, 16), (32, 16), (33, 16),
    (1024, 16), (3969, 16), (4096, 16), (33, 32), (17, 3),
])
def test_paged_decode_matches_logical_fp32_reference(length: int, page_size: int) -> None:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(137)
    pages = (length + page_size - 1) // page_size
    capacity = 2 * pages + 3
    storage = torch.full((2, 2, capacity, page_size, 64), torch.nan, dtype=torch.bfloat16, device=device)
    table = torch.arange(1, 2 * pages, 2, dtype=torch.int32, device=device).flip((0,))
    query = torch.randn((1, 64, 1, 14), generator=generator, device=device).to(torch.bfloat16).transpose(1, 3)
    logical = torch.randn((2, 2, length, 64), generator=generator, device=device).to(torch.bfloat16)
    padded = torch.nn.functional.pad(logical, (0, 0, 0, page_size * pages - length), value=torch.nan)
    storage.index_copy_(2, table.long(), padded.reshape(2, 2, pages, page_size, 64))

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


def test_default_page_size_and_reservation_on_cpu() -> None:
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=49, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
        num_hidden_layers=1, intermediate_size=64,
    ))
    executor = SharedExecutor(model)
    assert executor.kv_block_size == 16
    executor.submit(torch.tensor([[1]]), max_new_tokens=2, eos_token_ids=())
    assert executor.stats().reserved_kv_bytes == 16 * executor.kv_bytes_per_token


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=rocm)])
def test_executor_prefills_with_sdpa_then_decodes_without_gather(
    monkeypatch: pytest.MonkeyPatch, device: str,
) -> None:
    config = Qwen2Config(
        vocab_size=49, hidden_size=128, num_attention_heads=2, num_key_value_heads=1,
        num_hidden_layers=2, intermediate_size=64, max_position_embeddings=64,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(137)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = Qwen2ForCausalLM(config).to(device, dtype=dtype).eval()
    ids = torch.arange(1, 18, device=device).unsqueeze(0)
    reference = model.generate(
        ids, attention_mask=torch.ones_like(ids), generation_config=GenerationConfig(
            max_new_tokens=4, do_sample=False, eos_token_id=None, return_dict_in_generate=True, output_logits=True,
        ),
    )
    expected = reference.sequences[0, ids.shape[1]:].tolist()

    native = SharedExecutor(model, prefill_chunk_tokens=8)
    free_at_start = native.free_kv_blocks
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
    assert native.free_kv_blocks == free_at_start
    for actual, expected_step in zip(actual_logits, reference.logits, strict=True):
        torch.testing.assert_close(actual.float(), expected_step.float(), rtol=0.01, atol=0.01)
