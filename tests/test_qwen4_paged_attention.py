import pytest
import torch

from mini_pd_engine.qwen4_qsa import indexed_attention, indexed_prefill_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
@pytest.mark.parametrize("size", [1, 15, 16, 17, 65, 2051])
def test_direct_pages(size: int) -> None:
    dev = torch.device("cuda", 0)
    rng = torch.Generator(device=dev).manual_seed(12)
    physical = torch.randn((2, 1, 2, 4112, 256), dtype=torch.bfloat16, device=dev, generator=rng)
    table = torch.randperm(257, device=dev, dtype=torch.int32, generator=rng)
    pos = torch.arange(size, device=dev)
    rows = table[pos // 16] * 16 + pos % 16
    logical = physical.index_select(3, rows)
    options = dict(page_table=table, logical_length=size)
    q = torch.randn((1, 16, 5, 256), dtype=torch.bfloat16, device=dev, generator=rng)
    ids = torch.randint(-1, size + 2, (1, 5, 2051), device=dev, dtype=torch.int32, generator=rng)
    actual = indexed_prefill_attention(q, *physical, ids, 0.0625, **options)
    ref = indexed_prefill_attention(q, *logical, ids, 0.0625)
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
    narrow = indexed_prefill_attention(q, *physical, ids, 0.0625, split_channels=16, **options)
    assert torch.equal(narrow.view(torch.int16), ref.view(torch.int16))
    dense_ids = pos.int().expand(1, 5, size)
    dense = indexed_prefill_attention(q, *physical, dense_ids, 0.0625, **options)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, *(t.repeat_interleave(8, dim=1) for t in logical), scale=0.0625,
    )
    torch.testing.assert_close(dense.transpose(1, 2), expected, atol=0.016, rtol=0.02)
    for selected in (None, ids[:, 0]):
        step = q[:, :, :1].contiguous()
        result = indexed_attention(step, *physical, selected, 0.0625, **options)
        control = indexed_attention(step, *logical, selected, 0.0625)
        assert torch.equal(result.view(torch.int16), control.view(torch.int16))
        if selected is None:
            torch_ref = torch.nn.functional.scaled_dot_product_attention(
                step, *(t.repeat_interleave(8, dim=1) for t in logical), scale=0.0625,
            )
            torch.testing.assert_close(result.transpose(1, 2), torch_ref, atol=0.016, rtol=0.02)
    # Invalid pages must not read any adjacent tenant state.
    indices = torch.tensor([0, -1, size], device=dev, dtype=torch.int32)
    for invalid in (-1, 257):
        table[0] = invalid
        assert not indexed_attention(step, *physical, indices, 0.0625, **options).count_nonzero()


def test_empty_and_invalid_paged_layout() -> None:
    q = torch.empty((1, 16, 1, 256))
    kv = torch.empty((1, 2, 16, 256))
    table = torch.tensor([0], dtype=torch.int32)
    assert not indexed_attention(q, kv, kv, None, 1.0, page_table=table, logical_length=0).count_nonzero()
    for length in (None, -1, 17):
        with pytest.raises(ValueError):
            indexed_attention(q, kv, kv, None, 1.0, page_table=table, logical_length=length)
    with pytest.raises(ValueError):
        indexed_attention(q, kv, kv, None, 1.0, page_table=table.long(), logical_length=1)
