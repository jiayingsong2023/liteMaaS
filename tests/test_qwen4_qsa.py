import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from mini_pd_engine.qwen4_qsa import indexed_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
@pytest.mark.parametrize(("length", "mode"), [(13, "dense"), (2051, "dense"), (2052, "sparse"),
                                              (4096, "sparse"), (128, "masked"), (128, "empty")])
def test_indexed_qsa_matches_sdpa(length: int, mode: str) -> None:
    generator = torch.Generator().manual_seed(25)
    query = torch.randn((1, 16, 1, 256), generator=generator).to(device="cuda", dtype=torch.bfloat16)
    key, value = (
        torch.randn((1, 2, length + 8, 256), generator=generator).to(device="cuda", dtype=torch.bfloat16)
        [:, :, :length] for _ in range(2)
    )
    indices = None
    mask = None
    if mode != "dense":
        if mode == "sparse":
            selected = torch.randperm(length, generator=generator)[:2048].tolist()
        else:
            selected = []
        indices = torch.tensor(([length, -1, *selected] if mode != "empty" else []),
                               device="cuda", dtype=torch.int32)
        mask = torch.zeros(length, dtype=torch.bool, device="cuda")
        mask[selected] = True
        mask = mask.view(1, 1, 1, -1)
    scale = 256 ** -0.5
    expected = scaled_dot_product_attention(
        query, key.repeat_interleave(8, dim=1), value.repeat_interleave(8, dim=1), mask, scale=scale,
    ).transpose(1, 2)
    actual = indexed_attention(query, key, value, indices, scale)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.018)


@torch.inference_mode()
def test_unpadded_index_history_survives_first_sparse_step() -> None:
    from types import SimpleNamespace

    qwen4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.cache_utils import Cache, DynamicCompressedLayer

    from mini_pd_engine.qwen4_qsa import maintain_index_history

    config = SimpleNamespace(
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=2048,
        indexer_compress_ratio=4, hidden_size=64, rms_norm_eps=1e-6,
    )
    indexer = qwen4.Qwen4MoeTextQSAIndexer(config, 0).eval()
    reference, fast = (Cache(layers=[DynamicCompressedLayer()]) for _ in range(2))
    generator = torch.Generator().manual_seed(21)
    hidden = torch.randn((1, 2054, 64), generator=generator)
    angle = torch.randn((1, 2054, 8), generator=generator)
    cos = torch.cat((angle.cos(), angle.cos()), dim=-1)
    sin = torch.cat((angle.sin(), angle.sin()), dim=-1)
    counts = torch.arange(2055).unsqueeze(0)
    for cache in (reference, fast):
        indexer(hidden[:, :2047], (cos[:, :2047], sin[:, :2047]), counts[:, :2048], cache=cache)
    for length in range(2048, 2055):
        x = hidden[:, length - 1:length]
        position = cos[:, length - 1:length], sin[:, length - 1:length]
        mask = counts[:, :length + 1]
        expected = indexer(x, position, mask, cache=reference)
        if length <= 2051:
            maintain_index_history(indexer, x, position, mask, fast, length)
        else:
            selected = indexer(x, position, mask, cache=fast)
            torch.testing.assert_close(selected, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            fast.get_compression_tail(0), reference.get_compression_tail(0), rtol=0, atol=0,
        )
        complete = length // config.indexer_compress_ratio
        torch.testing.assert_close(
            fast.layers[0].compressed_states["indexer"][:, :complete],
            reference.layers[0].compressed_states["indexer"][:, :complete],
            rtol=0, atol=0,
        )
