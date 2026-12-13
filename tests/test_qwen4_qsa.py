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
    baseline = indexed_prefill_attention(query, key, value, indices, scale, tile=tile, channel_first=False)
    assert torch.equal(actual.view(torch.int16), baseline.view(torch.int16))
    expected = scaled_dot_product_attention(
        query, key.repeat_interleave(8, dim=1), value.repeat_interleave(8, dim=1), mask, scale=scale,
    ).transpose(1, 2)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.018)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize("layout", ["aligned", "offset", "odd-stride"])
@torch.inference_mode()
def test_prefill_split_bits_and_workspace(layout: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from typing import Any

    from mini_pd_engine.qwen4_qsa import _prefill_indexed_split, indexed_prefill_attention

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    rng = torch.Generator(device="cuda").manual_seed(74)
    length = 513 if layout == "aligned" else 5
    context = 32768

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=rng)

    query = rand(1, length, 16, 256).transpose(1, 2)
    if layout == "offset":
        query = rand(1, query.numel() + 1)[:, 1:].view_as(query)
    elif layout == "odd-stride":
        query = rand(1, 16, length, 257)[..., :256]
    key = rand(1, 2, context, 256)
    value = rand(1, context, 2, 256).transpose(1, 2)
    indices = torch.randint(context, (1, length, 2051), device="cuda", dtype=torch.int32, generator=rng)
    indices[:, 0] = -1
    indices[:, 1, 64:] = context
    indices[:, -1, -3:] = context - 1

    # Capture only initialized columns and active queries before the next
    # launch reuses the workspace. Compare even the FP32 log2 masses by bits.
    launch = _prefill_indexed_split.run
    partials: list[torch.Tensor] = []
    grids: list[tuple[int, ...]] = []

    def capture(*args: Any, **kwargs: Any) -> Any:
        result = launch(*args, **kwargs)
        grid = kwargs["grid"]
        grids.append(grid)
        rows = grid[0] if len(grid) == 3 else grid[0] // 2
        partials.append(args[4][:rows, ..., :257].view(torch.int32).clone())
        return result

    monkeypatch.setattr(_prefill_indexed_split, "run", capture)
    inputs = (query, key, value, indices, 0.0625)
    baseline = indexed_prefill_attention(*inputs, split_channels=32)
    reference = partials.pop()
    for channels in (64, 16):
        grids.clear()
        partials.clear()
        output = indexed_prefill_attention(*inputs, split_channels=channels)
        assert grids == ([(512, 33, 2), (1, 33, 2)] if layout == "aligned" else [(length * 2, 33)])
        assert torch.equal(torch.cat(partials), reference)
        assert torch.equal(output.view(torch.int16), baseline.view(torch.int16))
    with pytest.raises(ValueError, match="split channels"):
        indexed_prefill_attention(*inputs, split_channels=128)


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


def test_sparse_graph_requires_pruning_and_respects_last_physical_slot() -> None:
    from types import SimpleNamespace

    from mini_pd_engine.qwen4_graph import SegmentedDecode

    config = SimpleNamespace(indexer_compress_ratio=4, indexer_budget=2048)
    body = SimpleNamespace(config=config, layers=[])
    segments = SegmentedDecode(SimpleNamespace(model=body), None, {}, replay=True, sparse_capacity=32768)
    assert not segments.supports_sparse(0, 1)
    assert not segments.supports_sparse(2050, 100)
    assert segments.supports_sparse(2051, 100)
    assert not segments.supports_sparse(32768, 1)
    assert segments.supports_sparse(32767, 2)
    assert not segments.supports_sparse(32767, 3)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@torch.inference_mode()
def test_sparse_shared_gate_matches_ordered_fp32_accumulation() -> None:
    from mini_pd_engine.qwen4_sparse_graph import shared_gate

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    rng = torch.Generator().manual_seed(412)
    x = torch.randn((1024, 2048), generator=rng).bfloat16()
    w = torch.randn((1, 2048), generator=rng).bfloat16()
    # Deliberate cancellation exposes a different reduction order in BF16.
    x[0].zero_()
    x[0, :3] = torch.tensor([2**25, 1, -(2**25)], dtype=torch.bfloat16)
    w[0, :3] = 1
    expected = torch.zeros((len(x), 1))
    for col in (x.float() * w.float()).split(1, 1):
        expected.add_(col)
    assert expected[0, 0].item() == 0
    actual = shared_gate(x.cuda(), w.cuda())
    assert torch.equal(actual.cpu(), expected.bfloat16())
    assert shared_gate(x[:0].cuda(), w.cuda()).shape == (0, 1)
    with pytest.raises(ValueError):
        shared_gate(x[:, :512].cuda(), w.cuda())


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(("heads", "width", "stride"), [(16, 256, 512), (2, 256, 256), (4, 128, 128)])
@torch.inference_mode()
def test_sparse_normalize_rotate_preserves_bf16_roundings(heads: int, width: int, stride: int) -> None:
    from types import SimpleNamespace

    from mini_pd_engine.qwen4_sparse_graph import normalize_rotate

    rng = torch.Generator(device="cuda").manual_seed(809)
    norm = SimpleNamespace(weight=torch.randn(width, device="cuda", generator=rng).bfloat16(), eps=1e-6)
    for _ in range(32):
        x = torch.randn((1, 1, heads, stride), device="cuda", generator=rng).bfloat16()[..., :width]
        angle = torch.randn((1, 1, 64), device="cuda", generator=rng)
        cos, sin = angle.cos().bfloat16(), angle.sin().bfloat16()
        normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + norm.eps)
        expected = (normalized * (1 + norm.weight.float())).bfloat16()
        a, b = expected[..., :64].chunk(2, dim=-1)
        expected[..., :64] = expected[..., :64] * cos + torch.cat((-b, a), dim=-1) * sin
        actual = normalize_rotate(x, norm, (cos, sin))
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@torch.inference_mode()
def test_sparse_graph_reseeds_mixed_prefixes_and_incomplete_groups() -> None:
    from types import SimpleNamespace

    from torch import nn

    qwen4 = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.cache_utils import Cache, DynamicCompressedLayer

    from mini_pd_engine.qwen4_qsa import SingleTokenQSA
    from mini_pd_engine.qwen4_sparse_graph import SparseQSAGraph

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")

    cfg = SimpleNamespace(indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048,
                          indexer_compress_ratio=4, hidden_size=2048, rms_norm_eps=1e-6)
    attention = nn.Module()
    attention.layer_idx = 0
    attention.head_dim = 256
    attention.scaling = 0.0625
    attention.indexer = qwen4.Qwen4MoeTextQSAIndexer(cfg, 0)
    attention.q_norm = qwen4.Qwen4MoeTextRMSNorm(256)
    attention.k_norm = qwen4.Qwen4MoeTextRMSNorm(256)
    attention.q_proj = nn.Linear(2048, 1024, bias=False)
    attention.k_proj = nn.Linear(2048, 512, bias=False)
    attention.v_proj = nn.Linear(2048, 512, bias=False)
    attention.o_proj = nn.Linear(512, 2048, bias=False)
    module = SingleTokenQSA(attention, direct_index=True).to(device="cuda", dtype=torch.bfloat16).eval()
    rng = torch.Generator(device="cuda").manual_seed(561)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=rng, device="cuda", dtype=torch.bfloat16)

    def mix(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return x[..., :2048], x, x.new_ones((1, 1, 4))

    mlp = SimpleNamespace(
        shared_expert=nn.Identity(), gate=lambda x: (None, None, None), experts=lambda x, *_: x,
        shared_expert_gate=SimpleNamespace(weight=rand(1, 2048)),
    )
    layer = SimpleNamespace(self_attn=module, attn_hyper_connection=mix, mlp_hyper_connection=mix, mlp=mlp)
    position = torch.empty(1, dtype=torch.long, device="cuda")
    rotary = rand(1, 1, 64), rand(1, 1, 64)
    workspace = None
    for start in (2051, 2055, 2052):
        cache = Cache(layers=[DynamicCompressedLayer()])
        cache.update(rand(1, 2, start, 256), rand(1, 2, start, 256), 0)
        cached = cache.layers[0]
        cached.compression_tails["indexer"] = rand(1, 4, 256)
        cached.compressed_states["indexer"] = rand(1, start // 4, 128)
        position.fill_(start)
        if workspace is None:
            workspace = SparseQSAGraph(layer, cached, 2060, rand(1, 1, 8192), position, rotary)
        else:
            workspace.seed(cached)
        for pos in range(start, 2060):
            x = rand(1, 1, 8192)
            position.fill_(pos)
            for t in rotary:
                t.copy_(rand(1, 1, 64))
            result = workspace.replay(x, pos + 1)
            mask = torch.arange(pos + 2, device="cuda").view(1, -1)
            out, _ = module(mix(x)[0], rotary, mask, cache, qsa_unpadded=True)
            residual = x + out.repeat(1, 1, 4)
            h = mix(residual)[0]
            gate = torch.nn.functional.linear(h, mlp.shared_expert_gate.weight)
            expected = residual + (h + h * gate.sigmoid()).repeat(1, 1, 4)
            assert torch.equal(result, expected)
            assert torch.equal(workspace.k[:, :, :pos + 1], cached.keys)
            assert torch.equal(workspace.v[:, :, :pos + 1], cached.values)
            count = (pos + 1) // 4
            assert torch.equal(workspace.pooled[:, :count], cached.compressed_states["indexer"][:, :count].float())


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
def test_sparse_shared_expert_addition_matches_torch() -> None:
    from mini_pd_engine.qwen4_sparse_graph import add_shared

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    rng = torch.Generator(device="cuda").manual_seed(108)
    gate = torch.linspace(-100, 100, 2048, device="cuda").bfloat16().view(-1, 1)
    routed, shared = (torch.randn((len(gate), 2048), generator=rng, device="cuda").bfloat16() for _ in range(2))
    expected = routed + gate.sigmoid() * shared
    actual = add_shared(routed, shared, gate)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert add_shared(routed[:0], shared[:0], gate[:0]).shape == (0, 2048)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(("heads", "width", "stride"), [(16, 256, 512), (2, 256, 256), (4, 128, 128)])
def test_ordered_head_variance_matches_torch_before_and_after_rotation(heads: int, width: int, stride: int) -> None:
    from types import SimpleNamespace

    from mini_pd_engine.qwen4_sparse_graph import _head_variance, normalize_rotate

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151 reduction layout")
    rng = torch.Generator(device="cuda").manual_seed(132)
    norm = SimpleNamespace(weight=torch.randn(width, device="cuda", generator=rng).bfloat16(), eps=1e-6)
    x = torch.randn((128, 1, 1, heads, stride), device="cuda", generator=rng)
    x *= (torch.randn(x.shape, device="cuda", generator=rng) * 3).exp()
    x[0].zero_()
    x = x.bfloat16()[..., :width]
    # Compute the reference one token at a time so Torch retains its Decode reduction tree.
    reference = torch.stack([row.float().square().mean(-1) + norm.eps for row in x])
    actual = torch.empty_like(reference)
    _head_variance[(len(x) * heads,)](
        x, actual, stride, width, heads, norm.eps, num_warps=1, enable_fp_fusion=False,
    )
    assert torch.equal(actual.view(torch.int32), reference.view(torch.int32))
    angle = torch.randn((1, 1, 64), device="cuda", generator=rng)
    rotary = angle.cos().bfloat16(), angle.sin().bfloat16()
    for row in x[:16]:
        control = normalize_rotate(row, norm, rotary)
        optimized = normalize_rotate(row, norm, rotary, ordered_rms=True)
        assert torch.equal(optimized.view(torch.int16), control.view(torch.int16))


def test_indexed_prefill_rejects_empty_prompt() -> None:
    from mini_pd_engine.qwen4_qsa import indexed_prefill_attention

    q = torch.empty(1, 16, 0, 256, dtype=torch.bfloat16)
    kv = torch.empty(1, 2, 0, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="QSA prefill"):
        indexed_prefill_attention(q, kv, kv, torch.empty(1, 0, 2051, dtype=torch.int32), 0.0625)


def _check_prefill_scores(length: int, groups: int) -> None:
    from mini_pd_engine.qwen4_qsa import _prefill_index_scores

    rng = torch.Generator(device="cuda").manual_seed(113)
    q = torch.randn((1, length, 4, 128), generator=rng, device="cuda", dtype=torch.bfloat16)
    pooled = torch.randn((1, groups, 128), generator=rng, device="cuda", dtype=torch.bfloat16)
    scores = torch.matmul(q.float(), pooled.transpose(-1, -2).float().unsqueeze(1))
    expected = scores.relu().sum(dim=-2) / 128 ** 0.5
    assert torch.equal(_prefill_index_scores(q, pooled).view(torch.int32), expected.view(torch.int32))


def _check_prefill_groups(ties: bool) -> None:
    from types import SimpleNamespace

    from transformers.cache_utils import Cache, DynamicCompressedLayer
    from transformers.models.qwen4_moe import modeling_qwen4_moe as qwen4

    from mini_pd_engine.qwen4_qsa import prefill_indices

    config = SimpleNamespace(
        indexer_n_heads=4, indexer_kv_heads=1, indexer_head_dim=128, indexer_budget=2048,
        indexer_compress_ratio=4, hidden_size=64, rms_norm_eps=1e-6,
    )
    indexer = qwen4.Qwen4MoeTextQSAIndexer(config, 0).to(device="cuda", dtype=torch.bfloat16).eval()
    reference, fast = (Cache(layers=[DynamicCompressedLayer()]) for _ in range(2))
    rng = torch.Generator(device="cuda").manual_seed(113)
    hidden = torch.randn((1, 2063, 64), generator=rng, device="cuda", dtype=torch.bfloat16)
    if ties:
        hidden.zero_()
    angle = torch.randn((1, 2063, 32), generator=rng, device="cuda").repeat(1, 1, 2)
    counts = torch.arange(2064, device="cuda").unsqueeze(0)
    start = 0
    for end in (2047, 2052, 2054, 2063):
        x = hidden[:, start:end]
        phase = angle[:, start:end]
        position = phase.cos().bfloat16(), phase.sin().bfloat16()
        mask = counts[:, :end + 1]
        expected = indexer(x, position, mask, cache=reference)
        actual = prefill_indices(indexer, x, position, mask, fast)
        assert actual.dtype == expected.dtype == torch.int32
        assert torch.equal(actual, expected)
        assert torch.equal(fast.get_compression_tail(0).view(torch.int16),
                           reference.get_compression_tail(0).view(torch.int16))
        assert torch.equal(fast.layers[0].compressed_states["indexer"].view(torch.int16),
                           reference.layers[0].compressed_states["indexer"].view(torch.int16))
        start = end


@torch.inference_mode()
def _pinned_prefill_checks(rank: int, check_groups: bool) -> None:
    from mini_pd_engine.qwen4 import configure_qwen4_blas

    configure_qwen4_blas(torch.device("cuda", rank))
    torch.manual_seed(113)
    if check_groups:
        for ties in (False, True):
            _check_prefill_groups(ties)
    else:
        for shape in ((0, 0), (2, 1), (7, 513), (1533, 8064), (2048, 8192)):
            _check_prefill_scores(*shape)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize("check_groups", [False, True], ids=["scores", "ordered-groups-and-cache"])
def test_pinned_prefill_index_bits(check_groups: bool) -> None:
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    if check_groups:
        pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    # Set the rocBLAS policy before the first GEMM without changing other tests' handles.
    torch.multiprocessing.spawn(_pinned_prefill_checks, args=(check_groups,), nprocs=1)


def test_qsa_prefill_defaults_to_reference_indexer_without_pinned_blas() -> None:
    from mini_pd_engine.qwen4_qsa import SingleTokenQSA

    layer = torch.nn.Module()
    assert not SingleTokenQSA(layer, indexed_prefill=True).optimize_prefill
    assert not SingleTokenQSA(layer, optimize_prefill=True).optimize_prefill
    assert SingleTokenQSA(layer, indexed_prefill=True, optimize_prefill=True).optimize_prefill
