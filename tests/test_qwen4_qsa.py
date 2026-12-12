import pytest
import torch
from torch.nn.functional import scaled_dot_product_attention

from mini_pd_engine.qwen4_qsa import indexed_attention


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(("context", "budget", "tile"), [(163, 133, 16), (32_768, 2051, 64)])
def test_indexed_qsa_prefill_matches_sdpa_across_split_tiles(context: int, budget: int, tile: int) -> None:
    from mini_pd_engine.qwen4_qsa import indexed_prefill_attention

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    generator = torch.Generator().manual_seed(58)
    query = torch.randn((1, 16, 5, 256), generator=generator).to(device="cuda", dtype=torch.bfloat16)
    key, value = (
        torch.randn((1, 2, context, 256), generator=generator).to(device="cuda", dtype=torch.bfloat16)
        for _ in range(2)
    )
    mask = torch.zeros((1, 1, 5, context), dtype=torch.bool, device="cuda")
    indices = torch.full((1, 5, budget), -1, dtype=torch.int32, device="cuda")
    for row, length in enumerate((0, 1, 66, budget - 7, budget - 1)):
        selection = torch.randperm(context, generator=generator)[:length].to("cuda")
        indices[0, row, :length] = selection.to(torch.int32)
        mask[0, 0, row, selection] = True
    indices[..., -1] = key.shape[2]
    scale = 256 ** -0.5
    actual = indexed_prefill_attention(query, key, value, indices, scale, tile=tile)
    expected = scaled_dot_product_attention(
        query, key.repeat_interleave(8, dim=1), value.repeat_interleave(8, dim=1), mask, scale=scale,
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.018)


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


@pytest.mark.parametrize("direct", [False, True])
@torch.inference_mode()
def test_unpadded_index_history_survives_first_sparse_step(direct: bool) -> None:
    from types import SimpleNamespace

    qwen4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.cache_utils import Cache, DynamicCompressedLayer

    from mini_pd_engine.qwen4_qsa import maintain_index_history, select_unpadded_indices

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
            selected = (select_unpadded_indices(indexer, x, position, mask, fast, length)
                        if direct else indexer(x, position, mask, cache=fast))
            if direct:
                expected = expected.masked_fill(expected < 0, -1)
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


def test_qsa_index_workspace_keeps_only_complete_groups() -> None:
    from mini_pd_engine.qwen4_qsa import QSAIndexWorkspace

    workspace = QSAIndexWorkspace(16)
    all_groups = torch.arange(20, dtype=torch.bfloat16).view(1, 4, 5)
    initial = workspace.fp32_prefix(0, 0, 4, all_groups[:, :0])
    assert initial.shape == (1, 0, 5)
    pointer = initial.untyped_storage().data_ptr()
    for length in (5, 6, 7, 8, 9, 15, 16):
        complete = all_groups[:, :length // 4]
        prefix = workspace.fp32_prefix(0, length, 4, complete.clone())
        assert torch.equal(prefix, complete.float())
        assert prefix.untyped_storage().data_ptr() == pointer
    # A discontinuous position reseeds and two layer slots have independent histories.
    replacement = all_groups[:, :1] + 3
    assert torch.equal(workspace.fp32_prefix(0, 5, 4, replacement), replacement.float())
    assert torch.equal(workspace.fp32_prefix(1, 5, 4, all_groups[:, :1]), all_groups[:, :1].float())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
@torch.inference_mode()
def test_qsa_index_optimization_preserves_scores_and_order_at_32k() -> None:
    from mini_pd_engine.qwen4_qsa import QSAIndexWorkspace, _expand_index_groups, _rank_index_groups

    rng = torch.Generator(device="cuda").manual_seed(888)
    pooled = torch.randn((1, 8192, 128), dtype=torch.bfloat16, device="cuda", generator=rng)
    query = torch.randn((1, 1, 4, 128), dtype=torch.bfloat16, device="cuda", generator=rng).float()
    workspace = QSAIndexWorkspace(32768)
    for length in range(32759, 32769):
        count, tail = divmod(length, 4)
        keys = pooled[:, :count].clone()
        old_matrix = keys.transpose(-1, -2).float().unsqueeze(1)
        new_matrix = workspace.fp32_prefix(0, length, 4, keys).transpose(-1, -2).unsqueeze(1)
        assert old_matrix.stride()[-2:] == new_matrix.stride()[-2:]
        old_scores = torch.matmul(query, old_matrix)
        new_scores = torch.matmul(query, new_matrix)
        assert torch.equal(old_scores.view(torch.int32), new_scores.view(torch.int32))
        # All-zero scores exercise tied Top-k, including the unfinished-group sentinel.
        for scores in (new_scores, torch.zeros_like(new_scores)):
            groups = _rank_index_groups(scores, 128, tail, 512)
            expected = _expand_index_groups(groups, 4, count, tail)
            assert torch.equal(_expand_index_groups(groups, 4, count, tail, fused=True), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
@torch.inference_mode()
def test_reserved_qsa_kv_keeps_prefix_and_indexed_attention_bits() -> None:
    from types import SimpleNamespace

    from mini_pd_engine.qwen4_qsa import ReservedQSAKV

    rng = torch.Generator(device="cuda").manual_seed(989)
    keys, values = (
        torch.randn((1, 2, 2056, 256), device="cuda", dtype=torch.bfloat16, generator=rng)
        for _ in range(2)
    )
    q = torch.randn((1, 16, 1, 256), device="cuda", dtype=torch.bfloat16, generator=rng)
    layer = SimpleNamespace(keys=keys[:, :, :2049].clone(), values=values[:, :, :2049].clone())
    indices = torch.tensor([2048, 2047, 0, -1, 2050, 2056], device="cuda", dtype=torch.int32)
    reservation = ReservedQSAKV(2055)
    pointer = None
    for i in range(2049, 2055):
        if i == 2053:
            # Replace the visible tensors while retaining the same cache length.
            layer.keys, layer.values = layer.keys.clone(), layer.values.clone()
            pointer = None
        old_length = layer.keys.shape[2]
        reference = tuple(torch.cat((old, new[:, :, i:i + 1]), dim=2)
                          for old, new in zip((layer.keys, layer.values), (keys, values), strict=True))
        actual = reservation.append(0, layer, keys[:, :, i:i + 1], values[:, :, i:i + 1])
        assert actual is not None and layer.keys.shape[2] == old_length + 1
        assert all(torch.equal(a.contiguous().view(torch.int16), b.view(torch.int16))
                   for a, b in zip(actual, reference, strict=True))
        assert torch.equal(
            indexed_attention(q, *actual, indices, 0.0625).view(torch.int16),
            indexed_attention(q, *reference, indices, 0.0625).view(torch.int16),
        )
        new_pointer = layer.keys.untyped_storage().data_ptr()
        if pointer is not None:
            assert pointer == new_pointer
        pointer = new_pointer
    full = layer.keys
    assert reservation.append(0, layer, keys[:, :, -1:], values[:, :, -1:]) is None
    assert layer.keys is full


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_qsa_shared_q8_input_preserves_projection_bits() -> None:
    from mini_pd_engine.qwen4_q8 import Q8Projection, join_projections, qsa_qkv_from_shared_quantization

    if not torch.version.hip or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    rng = torch.Generator(device="cuda").manual_seed(918)

    def projection(rows: int) -> Q8Projection:
        codes = torch.randint(-128, 128, (rows, 2048), generator=rng, device="cuda", dtype=torch.int8)
        scales = torch.randn((rows, 64), generator=rng, device="cuda", dtype=torch.float16) * 0.004
        module = Q8Projection(codes, scales)
        module.integer_activations = True
        return module

    q, k, v = (projection(rows) for rows in (8192, 512, 512))
    joined = join_projections(k, v)
    for _ in range(3):
        x = torch.randn((1, 1, 2048), generator=rng, device="cuda", dtype=torch.bfloat16)
        expected = tuple(m(x) for m in (q, k, v))
        actual = qsa_qkv_from_shared_quantization(x, q, joined)
        assert all(torch.equal(a.view(torch.int16), e.view(torch.int16))
                   for a, e in zip(actual, expected, strict=True))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_static_kv_uses_live_device_position() -> None:
    q = torch.randn((1, 16, 1, 256), device="cuda", dtype=torch.bfloat16)
    key, value = (torch.randn((1, 2, 128, 256), device="cuda", dtype=torch.bfloat16) for _ in range(2))
    position = torch.empty(1, device="cuda", dtype=torch.long)
    for length in (1, 17, 128):
        position.fill_(length - 1)
        expected = indexed_attention(q, key[:, :, :length], value[:, :, :length], None, 0.0625)
        actual = indexed_attention(q, key, value, None, 0.0625, position=position)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
