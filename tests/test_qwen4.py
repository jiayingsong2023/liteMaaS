from contextlib import contextmanager
import os
from types import SimpleNamespace
from typing import Iterator

import pytest
import torch
from torch import nn

from mini_pd_engine.qwen4 import (
    BLASPolicy, DiskExperts, ExpertCache, PackedExpertCache, ReferenceModel, configure_qwen4_blas, generate,
)
from mini_pd_engine.qwen4_weights import TensorRows, WeightSpec, materialize_weight


@pytest.mark.parametrize(("device", "hip", "policy", "pinned"), (
    ("cuda", "rocm", "rocblas", True), ("cuda", "rocm", "inherit", False),
    ("cuda", None, "rocblas", False), ("cpu", "rocm", "rocblas", False),
))
def test_qwen4_blas_policy_at_process_start(
    monkeypatch: pytest.MonkeyPatch, device: str, hip: str | None, policy: BLASPolicy, pinned: bool,
) -> None:
    names = ("ROCBLAS_USE_HIPBLASLT", "ROCBLAS_USE_HIPBLASLT_BATCHED")
    for name in names:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(torch.version, "hip", hip)
    calls: list[tuple[str, str, str]] = []

    def choose(backend: str) -> None:
        calls.append((backend, os.environ[names[0]], os.environ[names[1]]))

    monkeypatch.setattr(torch.backends.cuda, "preferred_blas_library", choose)
    assert configure_qwen4_blas(torch.device(device), policy) == ("rocblas" if pinned else "inherit")
    assert calls == ([("cublas", "0", "0")] if pinned else [])
    assert tuple(os.environ[name] for name in names) == (("0", "0") if pinned else ("1", "1"))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(("rows", "width"), ((12288, 2048), (2048, 4096)))
def test_gdn_q8_global_cache_preserves_projection_bits(rows: int, width: int) -> None:
    from mini_pd_engine.qwen4_int8 import integer_q8_projection

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    rng = torch.Generator(device="cuda").manual_seed(499)
    codes = torch.randint(-128, 128, (rows, width), device="cuda", dtype=torch.int8, generator=rng)
    scales = torch.randn((rows, width // 32), device="cuda", dtype=torch.float16, generator=rng) * 0.003
    for dtype, bits in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
        expected = torch.empty(rows, dtype=dtype, device="cuda")
        actual = torch.empty_like(expected)
        for sample in range(6):
            x = torch.randn((1, width), device="cuda", dtype=torch.bfloat16, generator=rng)
            if sample == 0:
                x.zero_()
            integer_q8_projection(x, codes, scales, expected)
            integer_q8_projection(x, codes, scales, actual, group_weight_cache=".cg")
            assert torch.equal(actual.view(bits), expected.view(bits))


def test_expert_pair_decodes_only_the_selected_expert() -> None:
    reads: list[tuple[str, int, int]] = []
    matrix = torch.arange(24).view(6, 4)

    def read(name: str, start: int, count: int) -> torch.Tensor:
        reads.append((name, start, count))
        rows = matrix[start:start + count]
        return rows if name == "gate" else -rows

    spec = WeightSpec((TensorRows("gate", 0, (3, 2, 4)), TensorRows("up", 0, (3, 2, 4))),
                      (3, 4, 4), "expert_pair")
    result = materialize_weight(spec, read, expert=1)
    torch.testing.assert_close(result, torch.cat((matrix[2:4], -matrix[2:4])))
    assert reads == [("gate", 2, 2), ("up", 2, 2)]
    with pytest.raises(ValueError, match="expert index"):
        materialize_weight(spec, read, expert=3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_packed_expert_prefill_preserves_reference_bfloat16_outputs() -> None:
    from mini_pd_engine.gguf_quant import decode_blocks
    from mini_pd_engine.qwen4_prefill import packed_expert_prefill, unpack_experts

    rng = torch.Generator().manual_seed(43)
    width = intermediate = 256
    blocks = 3 * width * intermediate // 256
    raw = torch.randint(0, 256, (13, blocks, 144), generator=rng, dtype=torch.uint8).to("cuda")
    raw[..., :4] = torch.tensor([0, 24, 0, 22], device="cuda", dtype=torch.uint8)
    slab = raw.flatten(1)
    dense = decode_blocks(raw, 12, dtype=torch.bfloat16).view(13, -1)
    selected = torch.tensor([1, 0, 8], device="cuda")
    torch.testing.assert_close(unpack_experts(slab, selected, 3), dense[selected + 3], atol=0, rtol=0)
    hidden = torch.randn((4, width), generator=rng).to(device="cuda", dtype=torch.bfloat16)
    topk = torch.tensor([[7, 0, 8], [1, 4, 6], [5, 3, 2], [9, 0, 8]], device="cuda")
    scores = torch.randn((4, 3), generator=rng).softmax(-1).to(device="cuda", dtype=torch.bfloat16)
    expected = torch.zeros_like(hidden)
    for expert in sorted(topk.unique().tolist()):
        token, route = torch.where(topk == expert)
        weights = dense[3 + expert]
        gate_up, down = weights.split((2 * intermediate * width, intermediate * width))
        gate, up = torch.nn.functional.linear(hidden[token], gate_up.view(-1, width)).chunk(2, dim=-1)
        value = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, down.view(width, intermediate))
        expected.index_add_(0, token, value * scores[token, route, None])
    actual = packed_expert_prefill(hidden, topk, scores, slab, 3, intermediate)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_experts_match_dense_math_and_reuse_cache() -> None:
    matrix = torch.arange(8, dtype=torch.float32).view(4, 2) / 10
    weights = SimpleNamespace(read=lambda n, a, c: matrix[a:a + c])
    spec = WeightSpec((TensorRows("mm", 0, (2, 2, 2)),), (2, 2, 2))
    down = WeightSpec((TensorRows("dm", 0, (2, 2, 1)),), (2, 2, 1))
    down_matrix = torch.arange(4, dtype=torch.float32).view(4, 1) / 5
    weights.read = lambda n, a, c: (matrix if n == "mm" else down_matrix)[a:a + c]
    cache = ExpertCache(64)
    experts = DiskExperts(1, weights, cache, spec, down)
    hidden = torch.tensor([[1.0, 2.0], [2.0, 1.0]])
    index = torch.tensor([[1], [0]])
    score = torch.tensor([[0.4], [0.6]])
    expected = []
    for i, expert in enumerate([1, 0]):
        gate, up = matrix[2 * expert:2 * expert + 2] @ hidden[i]
        expected.append(down_matrix[2 * expert:2 * expert + 2, 0] * (gate.sigmoid() * gate) * up * score[i])
    torch.testing.assert_close(experts(hidden, index, score), torch.stack(expected))
    torch.testing.assert_close(experts(hidden, index, score), torch.stack(expected))
    assert (cache.misses, cache.hits, cache.bytes) == (2, 2, 48)


def test_expert_cache_evicts_least_recently_used() -> None:
    pair = torch.zeros(2), torch.zeros(2)
    cache = ExpertCache(32)
    cache.put((0, 0), pair)
    cache.put((0, 1), pair)
    assert cache.get((0, 0)) is not None
    cache.put((1, 0), pair)
    assert cache.get((0, 1)) is None
    assert cache.get((0, 0)) is not None and cache.bytes == 32


def test_qwen4_generation_rejects_invalid_context_and_tracks_cache() -> None:
    pending_decode_inputs = [3]

    class FakeModel(nn.Module):
        config = SimpleNamespace(vocab_size=4)

        def forward(self, *, input_ids: torch.Tensor, cache: object, use_cache: bool, logits_to_keep: int):
            assert use_cache and logits_to_keep == 1
            if cache is None:
                counters.packed_bytes_read += 7
                assert input_ids.tolist() == [[1, 2]]
                logits = torch.tensor([[[0, 1, 2, 3]]])
            else:
                counters.packed_bytes_read += 3
                assert input_ids.tolist() == [[pending_decode_inputs.pop(0)]]
                logits = torch.tensor([[[2, 1, 0, 0]]])
            return SimpleNamespace(logits=logits, past_key_values=self)

    counters = SimpleNamespace(device=torch.device("cpu"), packed_bytes_read=0)
    model = ReferenceModel(FakeModel(), counters, ExpertCache(0), frozenset({0}))
    with pytest.raises(ValueError, match="context"):
        generate(model, [], 1)
    with pytest.raises(ValueError, match="context"):
        generate(model, [1] * 4096, 1)
    result = generate(model, [1, 2], 3, phase_stats=True)
    assert result["output_ids"] == [3, 0]
    assert result["finish_reason"] == "stop"
    assert result["phases"]["prefill"]["packed_weight_bytes_read"] == 7
    assert result["phases"]["decode"]["packed_weight_bytes_read"] == 3
    with pytest.raises(ValueError, match="replay"):
        generate(model, [1, 2], 3, ignore_eos=True, replay_ids=[3])
    pending_decode_inputs.extend((1, 2))
    result = generate(model, [1, 2], 3, ignore_eos=True, replay_ids=[1, 2])
    assert result["output_ids"] == [3, 0, 0]
    assert result["replay_ids"] == [1, 2]
    assert not pending_decode_inputs


def test_qwen4_chunked_prefill_reuses_cache_and_emits_after_the_last_chunk() -> None:
    calls: list[list[int]] = []

    class FakeModel(nn.Module):
        config = SimpleNamespace(vocab_size=8, max_position_embeddings=32_768)

        def forward(self, *, input_ids: torch.Tensor, cache: list[int] | None, use_cache: bool,
                    logits_to_keep: int) -> SimpleNamespace:
            assert use_cache and logits_to_keep == 1
            chunk = input_ids[0].tolist()
            calls.append(chunk)
            history = [*(cache or []), *chunk]
            logits = torch.nn.functional.one_hot(torch.tensor([[(sum(history) % 8)]]), 8)
            return SimpleNamespace(logits=logits, cache=history)

    weights = SimpleNamespace(device=torch.device("cpu"))
    model = ReferenceModel(FakeModel(), weights, ExpertCache(0), frozenset())
    prompt = [1, 2, 3, 4, 5]
    actual = generate(model, prompt, 2, context_tokens=32_768, prefill_chunk_tokens=2)
    assert calls == [[1, 2], [3, 4], [5], [7]]
    assert actual["output_ids"] == generate(model, prompt, 2)["output_ids"] == [7, 6]
    with pytest.raises(ValueError, match="context"):
        generate(model, prompt, 2, context_tokens=32_769, prefill_chunk_tokens=2)


def test_packed_cache_preserves_current_routes_when_reusing_slots() -> None:
    @contextmanager
    def tensor_rows(name: str, start: int, count: int) -> Iterator[memoryview]:
        assert name == "weight" and count == 1
        with memoryview(bytes([start]) * 144) as rows:
            yield rows

    weights = SimpleNamespace(
        device=torch.device("cpu"), checkpoint=SimpleNamespace(tensor_rows=tensor_rows), packed_bytes_read=0,
    )
    parts = (TensorRows("weight", 0, (3, 1, 256)),)
    with pytest.raises(ValueError, match="complete route"):
        PackedExpertCache(weights, 1, 144, routes=2)
    cache = PackedExpertCache(weights, 2, 144, routes=2)
    assert cache.select(0, [2, 1], parts).tolist() == [[0, 1], [1, 0]]
    second = cache.select(0, [1, 0], parts)
    assert second.tolist() == [[1, 0], [1, 0]]
    assert cache.slab[second[0].long(), 0].tolist() == [0, 1]
    assert (cache.hits, cache.misses, weights.packed_bytes_read) == (1, 3, 432)


def test_resident_slots_transpose_packed_parts_into_expert_order() -> None:
    def read(name: str, first: int, count: int) -> torch.Tensor:
        offset = {"gate": 0, "down": 60}[name]
        return torch.arange(first + offset, first + offset + count, dtype=torch.uint8).repeat_interleave(2)

    weights = SimpleNamespace(
        device=torch.device("cpu"), read_packed=read,
        checkpoint=SimpleNamespace(tensors={name: SimpleNamespace(row_bytes=2) for name in ("gate", "down")}),
    )
    cache = PackedExpertCache(weights, 36, 4, routes=3, resident_experts=18)
    parts = (TensorRows("gate", 0, (18, 1, 256)), TensorRows("down", 1, (18, 1, 256)))
    cache.stage_layer(1, parts)
    assert cache.slab[18].tolist() == [0, 0, 61, 61]
    assert cache.slab[35].tolist() == [17, 17, 78, 78]
    assert cache.select(1, [17, 0, 7], parts).tolist() == [[18, 25, 35], [1, 2, 0]]
    assert (cache.hits, cache.misses) == (3, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
@pytest.mark.parametrize("ids", [[21, 1, 4], [4, 15, 3, 6, 14, 8, 2, 0]])
def test_device_routing_preserves_sorted_slots_and_scores(ids: list[int]) -> None:
    from mini_pd_engine.qwen4_q4k import resident_routing

    base = 39 * 256
    ordered = sorted(enumerate(ids), key=lambda entry: entry[1])
    expected = [[base + expert for _, expert in ordered], [position for position, _ in ordered]]
    routed = resident_routing(torch.tensor([ids], device="cuda"), base)
    assert routed.tolist() == expected


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
@pytest.mark.parametrize(("width", "intermediate", "routes"), [(512, 256, 3), (2048, 512, 8)])
def test_q4k_expert_matvec_matches_bfloat16_reference(width: int, intermediate: int, routes: int) -> None:
    from mini_pd_engine.gguf_quant import decode_blocks
    from mini_pd_engine.qwen4_q4k import packed_expert_forward

    capacity = routes + 1
    gate_blocks = 2 * intermediate * (width // 256)
    down_blocks = width * (intermediate // 256)
    generator = torch.Generator().manual_seed(7)
    blocks = torch.randint(256, (capacity, gate_blocks + down_blocks, 144), dtype=torch.uint8,
                           generator=generator).cuda()
    blocks[..., :4].copy_(torch.tensor([0, 5, 0, 5], dtype=torch.uint8, device="cuda"))
    slab = blocks.flatten(1)
    x = torch.randn((1, width), generator=generator).to(device="cuda", dtype=torch.bfloat16)
    slots = torch.randperm(capacity, generator=generator)[:routes].tolist()
    positions = torch.randperm(routes, generator=generator).tolist()
    routing = torch.tensor((slots, positions), device="cuda", dtype=torch.int32)
    scores = torch.randn((1, routes), generator=generator).softmax(-1).to(device="cuda", dtype=torch.bfloat16)
    expected = torch.zeros_like(x)
    for slot, position in zip(slots, positions, strict=True):
        gate_up = decode_blocks(blocks[slot, :gate_blocks], 12, dtype=x.dtype).reshape(2 * intermediate, width)
        down = decode_blocks(blocks[slot, gate_blocks:], 12, dtype=x.dtype).reshape(width, intermediate)
        gate, up = torch.nn.functional.linear(x, gate_up).chunk(2, dim=-1)
        value = torch.nn.functional.linear(torch.nn.functional.silu(gate) * up, down)
        expected += value * scores[0, position]
    result = packed_expert_forward(x, slab, routing, scores, intermediate)
    torch.testing.assert_close(result, expected, atol=0.001, rtol=0.02)


@pytest.mark.parametrize("operation", ["identity", "qkv", "v_rows", "v_columns"])
def test_q8_projection_preserves_weight_mapping(operation: str) -> None:
    from mini_pd_engine.gguf import TensorInfo
    from mini_pd_engine.gguf_quant import decode_blocks
    from mini_pd_engine.qwen4_q8 import load_q8_projection

    width = 128
    rows = 132 if operation == "qkv" else 128
    start = 3
    blocks = (torch.arange((start + rows) * (width // 32) * 34).view(start + rows, -1, 34) % 127).to(torch.uint8)
    blocks[..., :2] = torch.tensor([0, 33], dtype=torch.uint8)
    shape = (rows, width)
    spec = WeightSpec((TensorRows("weight", start, shape),), shape, operation, 2, 2, 32)
    info = TensorInfo("weight", (width, rows + start), 8, 0, blocks.numel())

    def read(name: str, first: int, count: int) -> torch.Tensor:
        assert name == "weight"
        return blocks[first:first + count]

    def reference(name: str, first: int, count: int) -> torch.Tensor:
        return decode_blocks(read(name, first, count), 8).view(count, width)

    linear = load_q8_projection(spec, info, read, torch.device("cpu"))
    hidden = torch.randn(2, width, generator=torch.Generator().manual_seed(9)).to(torch.bfloat16)
    expected = torch.nn.functional.linear(hidden, materialize_weight(spec, reference).to(hidden.dtype))
    torch.testing.assert_close(linear(hidden), expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_fused_q8_prefill_dequant_preserves_weight_bits_and_projection() -> None:
    from mini_pd_engine.qwen4_q8 import Q8Projection, dequantize_prefill_weight

    rng = torch.Generator().manual_seed(923)
    codes = torch.randint(-128, 128, (19, 128), generator=rng, dtype=torch.int8).to("cuda")
    codes[:, 0] = 0
    factors = torch.randn((19, 4), generator=rng).to(device="cuda", dtype=torch.float16)
    factors[0] = torch.tensor([-0.0, 2**-24, -2**-24, 65504], device="cuda", dtype=torch.float16)
    reference = (codes.unflatten(1, (-1, 32)).float() * factors.float()[..., None]).flatten(1).bfloat16()
    actual = dequantize_prefill_weight(codes, factors)
    assert torch.equal(actual.view(torch.int16), reference.view(torch.int16))
    projection = Q8Projection(codes, factors, prefill_rows=7)
    hidden = torch.randn((1, 65, 128), generator=rng).to(device="cuda", dtype=torch.bfloat16)
    expected = projection(hidden)
    projection.fused_prefill_dequant = True
    assert torch.equal(projection(hidden).view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_q8_prefill_dequant_exhausts_finite_scales_and_codes() -> None:
    from mini_pd_engine.qwen4_q8 import dequantize_prefill_weight

    bits = torch.arange(65536, dtype=torch.int32, device="cuda")
    scale = bits[(bits & 0x7C00) != 0x7C00].to(torch.int16).view(torch.float16)
    factors = scale[:, None].expand(-1, 8).contiguous()
    codes = torch.arange(-128, 128, dtype=torch.int16, device="cuda").to(torch.int8)
    codes = codes.expand(scale.numel(), -1).contiguous()
    expected = (codes.float() * scale[:, None].float()).bfloat16()
    actual = dequantize_prefill_weight(codes, factors)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
@pytest.mark.parametrize(("rows", "width"), [(13, 128), (2048, 4096)])
def test_q8_gpu_projection_matches_bfloat16_linear(rows: int, width: int) -> None:
    from mini_pd_engine.qwen4_q8 import Q8Projection

    device = torch.device("cuda", 0)
    generator = torch.Generator().manual_seed(18)
    codes = torch.randint(-127, 128, (rows, width), generator=generator, dtype=torch.int8).to(device)
    scales = (torch.rand((rows, width // 32), generator=generator) / 256).to(device=device, dtype=torch.float16)
    hidden = torch.randn(1, 1, width, generator=generator).to(device=device, dtype=torch.bfloat16)
    dense = (codes.unflatten(-1, (-1, 32)).float() * scales.float()[..., None]).flatten(-2).bfloat16()
    expected = torch.nn.functional.linear(hidden, dense)
    actual = Q8Projection(codes, scales)(hidden)
    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.012)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_fused_gdn_recurrence_tracks_float32_reference_state() -> None:
    from mini_pd_engine.qwen4_gdn import recurrent_step

    device = torch.device("cuda", 0)
    rng = torch.Generator().manual_seed(271)
    query, key = (
        torch.randn(36, 1, 1, 16, 128, generator=rng).to(device=device, dtype=torch.bfloat16) for _ in range(2)
    )
    value = torch.randn(36, 1, 1, 32, 128, generator=rng).to(device=device, dtype=torch.bfloat16)
    decay = -torch.rand(36, 1, 1, 32, generator=rng).to(device=device) / 8
    beta = torch.rand(36, 1, 1, 32, generator=rng).to(device=device, dtype=torch.bfloat16)
    current = torch.randn((1, 32, 128, 128), generator=rng).to(device) / 4
    reference = current.clone()
    persistent = current.clone()
    for q, k, v, g, b in zip(query, key, value, decay, beta, strict=True):
        actual, current = recurrent_step(q, k, v, g, b, current)
        optimized, updated = recurrent_step(q, k, v, g, b, persistent, inplace=True)
        assert updated.data_ptr() == persistent.data_ptr()
        assert torch.equal(optimized.view(torch.int16), actual.view(torch.int16))
        assert torch.equal(updated.view(torch.int32), current.view(torch.int32))
        qf, kf = (t[:, 0].float().repeat_interleave(2, dim=1) for t in (q, k))
        qf = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + 1e-6) / (128 ** 0.5)
        kf = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + 1e-6)
        reference = reference * g[:, 0, :, None, None].exp()
        error = (v[:, 0].float() - (reference * kf[..., None]).sum(-2)) * b[:, 0, :, None].float()
        reference = reference + kf[..., None] * error[..., None, :]
        expected = (reference * qf[..., None]).sum(-2).unsqueeze(1).bfloat16()
        torch.testing.assert_close(current, reference, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(actual, expected, atol=0.00025, rtol=0.009)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize("sigmoid", (False, True))
def test_fused_gdn_output_norm_preserves_bf16_bits(sigmoid: bool) -> None:
    from mini_pd_engine.qwen4_gdn import decode_output_norm

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    generator = torch.Generator(device="cuda").manual_seed(823)
    for hidden_scale, gate_scale in ((0.007, 0.5), (0.02, 1), (0.2, 1), (1, 1), (1, 3), (3, 8), (30, 1), (100, 10)):
        for _ in range(8):
            hidden = (torch.randn((32, 128), device="cuda", generator=generator) * hidden_scale).bfloat16()
            gate = (torch.randn((32, 128), device="cuda", generator=generator) * gate_scale).bfloat16()
            weight = (1 + torch.randn(128, device="cuda", generator=generator) * 0.2).bfloat16()
            fp32 = hidden.float()
            normalized = fp32 * torch.rsqrt(fp32.pow(2).mean(-1, keepdim=True) + 1e-6)
            activated = gate.float().sigmoid() if sigmoid else torch.nn.functional.silu(gate.float())
            expected = (weight * normalized.bfloat16() * activated).bfloat16()
            actual = decode_output_norm(hidden, gate, weight, 1e-6, sigmoid=sigmoid)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
def test_integer_expert_row_tuning_preserves_fp32_and_bf16_bits() -> None:
    from mini_pd_engine.qwen4_int8 import integer_projection

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    generator = torch.Generator(device="cuda").manual_seed(32768)
    gate_blocks = 1024 * 8
    packed = torch.randint(0, 256, (8, gate_blocks + 2048 * 2, 144), device="cuda", dtype=torch.uint8,
                           generator=generator)
    factors = packed[..., :4].view(torch.float16)
    factors.copy_((torch.rand(factors.shape, device="cuda", generator=generator) / 8192).half())
    slab = packed.flatten(1)
    routing = torch.arange(8, device="cuda", dtype=torch.int32)
    for shape, rows, offset, shared in (((1, 2048), 1024, 0, True), ((8, 1024), 2048, gate_blocks * 144, False)):
        for dtype, bits in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
            expected = torch.empty((8, rows), device="cuda", dtype=dtype)
            actual = torch.empty_like(expected)
            for sample in range(4):
                activations = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
                if sample == 0:
                    activations.zero_()
                integer_projection(activations, slab, routing, expected, offset=offset, shared=shared, fused_swiglu=not shared)
                integer_projection(
                    activations, slab, routing, actual, offset=offset, shared=shared, fused_swiglu=not shared, tune_rows=True,
                )
                assert torch.equal(actual.view(bits), expected.view(bits))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_gdn_pairwise_decay_fusion_is_bitwise_equal() -> None:
    from mini_pd_engine.qwen4_gdn_prefill import pairwise_decay_masked

    for seed, chunks, size in ((19, 1, 64), (23, 3, 64)):
        torch.manual_seed(seed)
        decay = -torch.rand((1, 4, chunks, size), device="cuda", dtype=torch.float32)
        cumulative = decay.cumsum(dim=-1).contiguous()
        upper = torch.ones((size, size), dtype=torch.bool, device="cuda").triu(1)
        expected = (cumulative.unsqueeze(-1) - cumulative.unsqueeze(-2)).masked_fill(upper, float("-inf"))
        assert torch.equal(pairwise_decay_masked(cumulative), expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_gdn_packed_reference_inputs_are_bitwise_equal() -> None:
    from mini_pd_engine.qwen4_gdn_prefill import pack_reference_inputs

    torch.manual_seed(731)
    batch, length, key_heads, value_heads, width = 1, 65, 2, 4, 128
    q = torch.randn((batch, length, key_heads, width), device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn((batch, length, value_heads, width), device="cuda", dtype=torch.bfloat16)
    beta = torch.rand((batch, length, value_heads), device="cuda", dtype=torch.bfloat16)
    decay = -torch.rand_like(beta)
    padded = 128

    actual = pack_reference_inputs(q, k, v, beta, decay, padded)
    expected = []
    for tensor in (q.repeat_interleave(value_heads // key_heads, dim=2),
                   k.repeat_interleave(value_heads // key_heads, dim=2), v):
        packed = tensor.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        expected.append(torch.nn.functional.pad(packed, (0, 0, 0, padded - length)))
    for tensor in (beta, decay):
        packed = tensor.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        expected.append(torch.nn.functional.pad(packed, (0, padded - length)))
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@torch.inference_mode()
def test_gdn_prefill_retains_state_across_chunks_and_decode() -> None:
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.cache_utils import DynamicCache

    from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet

    config = hf.Qwen4MoeTextConfig(
        hidden_size=128, num_hidden_layers=1, layer_types=["linear_attention"],
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=128, linear_value_head_dim=128, linear_conv_kernel_dim=4,
    )
    torch.manual_seed(271)
    layer = hf.Qwen4MoeTextGatedDeltaNet(config, 0).to(device="cuda", dtype=torch.bfloat16).eval()
    reference = SingleTokenGatedDeltaNet(layer).eval()
    optimized = SingleTokenGatedDeltaNet(layer, fused_prefill=True, prefill_scan_mode="paired-updates").eval()
    control_cache, actual_cache = (DynamicCache(config=config) for _ in range(2))
    for length in (129, 65, 64, 1):
        hidden = torch.randn((1, length, 128), device="cuda", dtype=torch.bfloat16)
        expected = reference(hidden, cache=control_cache)
        result = optimized(hidden, cache=actual_cache)
        assert torch.equal(result.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
        assert torch.equal(
            actual_cache.get_conv_state(0).contiguous().view(torch.int16),
            control_cache.get_conv_state(0).contiguous().view(torch.int16),
        )
        assert torch.equal(
            actual_cache.get_recurrent_state(0).contiguous().view(torch.int32),
            control_cache.get_recurrent_state(0).contiguous().view(torch.int32),
        )
        assert actual_cache.get_seq_length(0) == control_cache.get_seq_length(0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_gdn_prefill_scan_graph_preserves_state_and_falls_back_for_short_inputs() -> None:
    if not torch.version.hip:
        pytest.skip("requires ROCm graph capture")
    from mini_pd_engine.qwen4_gdn_prefill import PairedPrefillScanGraph, packed_reference_prefill

    torch.manual_seed(891)
    graph = PairedPrefillScanGraph()
    outputs = []
    with torch.inference_mode():
        for length in (2048, 2024, 65):
            q = torch.randn((1, length, 2, 128), device="cuda", dtype=torch.bfloat16)
            k = torch.randn_like(q)
            v = torch.randn((1, length, 4, 128), device="cuda", dtype=torch.bfloat16)
            decay = -torch.rand((1, length, 4), device="cuda")
            beta = torch.rand(decay.shape, device="cuda", dtype=torch.bfloat16)
            initial = outputs[-1][0][1] if outputs else None
            expected = packed_reference_prefill(q, k, v, decay, beta, initial, scan_mode="paired-updates")
            actual = packed_reference_prefill(
                q, k, v, decay, beta, initial, scan_mode="paired-updates-graph", scan_graph=graph,
            )
            outputs.append((actual, expected))
    assert graph.replays == 2
    for actual, expected in outputs:
        for got, want in zip(actual, expected):
            assert torch.equal(got.contiguous().view(torch.uint8), want.contiguous().view(torch.uint8))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_joined_shared_expert_matches_separate_projections() -> None:
    from mini_pd_engine.qwen4_q8 import JoinedSharedExpert, Q8Projection

    class Shared(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for name in ("gate_proj", "up_proj", "down_proj"):
                codes = torch.randint(-8, 8, (128, 128), dtype=torch.int8, device="cuda")
                scales = torch.full((128, 4), 0.0078125, dtype=torch.float16, device="cuda")
                setattr(self, name, Q8Projection(codes, scales))
            self.act_fn = torch.nn.functional.silu

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    reference = Shared()
    joined = JoinedSharedExpert(reference)
    for rows in (1, 3):
        x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
        torch.testing.assert_close(joined(x), reference(x), atol=0.003, rtol=0.025)
    assert joined.joined.codes.untyped_storage().data_ptr() == reference.up_proj.codes.untyped_storage().data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm graph capture")
@torch.inference_mode()
def test_decode_block_graph_replays_fresh_input_and_preserves_residual_alias() -> None:
    from mini_pd_engine.qwen4_graph import DecodeBlockGraph

    class Block(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return x.sigmoid(), x, x.square()

    device = torch.device("cuda", 0)
    block = Block().eval()
    graph = DecodeBlockGraph(block, (1, 8), device, torch.cuda.Stream(device=device)).eval()
    for rows in (1, 1, 3):
        x = torch.randn(rows, 8, device=device, dtype=torch.bfloat16)
        expected = block(x)
        actual = graph(x)
        assert actual[1] is x
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_recurrent_segments_stop_at_qsa_and_ple() -> None:
    from mini_pd_engine.qwen4_graph import recurrent_segments

    layers = nn.ModuleList(nn.Module() for _ in range(7))
    for index, layer in enumerate(layers):
        layer.ple = nn.Identity() if index == 1 else None
        if index != 4:
            layer.linear_attn = nn.Identity()
    assert recurrent_segments(layers) == {0: 1, 2: 4, 5: 7}
    assert recurrent_segments(layers, include_ple=True) == {0: 4, 5: 7}


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm graph capture")
@torch.inference_mode()
def test_segment_replay_restores_capture_state_and_rebinds_new_requests() -> None:
    from mini_pd_engine.qwen4_graph import RecurrentSegmentGraph

    def cache_with(value: int) -> SimpleNamespace:
        state = SimpleNamespace(
            conv_states=[torch.full((2,), value, device="cuda", dtype=torch.float32)],
            recurrent_states=[torch.full((2,), value * 10, device="cuda", dtype=torch.float32)],
            cumulative_length_linear=torch.tensor(value, device="cuda"),
        )
        return SimpleNamespace(layers=[None, state])

    cache = cache_with(2)
    experts = SimpleNamespace(hits=8)
    fixed = cache.layers[1]

    def execute(x: torch.Tensor) -> torch.Tensor:
        fixed.conv_states[0].add_(x)
        fixed.recurrent_states[0].add_(fixed.conv_states[0])
        fixed.cumulative_length_linear.add_(1)
        experts.hits += 8
        return fixed.recurrent_states[0] + fixed.cumulative_length_linear

    x = torch.ones(2, device="cuda")
    segment = RecurrentSegmentGraph(x, cache, 1, 2, execute, experts)
    assert experts.hits == 8
    assert fixed.conv_states[0].tolist() == [2, 2]
    assert fixed.recurrent_states[0].tolist() == [20, 20]
    assert fixed.cumulative_length_linear.item() == 2
    assert segment.replay(x).tolist() == [26, 26]
    assert segment.replay(x * 2).tolist() == [32, 32]
    other = cache_with(5)
    segment.bind(other)
    assert other.layers[1] is fixed
    assert segment.replay(x).tolist() == [62, 62]
    assert fixed.cumulative_length_linear.item() == 6

    with pytest.raises(ValueError, match="capture stream"):
        RecurrentSegmentGraph(x, cache, 1, 2, execute, experts, warmed=True)
    stream = torch.cuda.Stream()
    first = RecurrentSegmentGraph(x, cache, 1, 2, execute, experts, capture_stream=stream)
    original = fixed
    cache = cache_with(2)
    fixed = cache.layers[1]
    calls = []

    def counted(value: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return execute(value)

    second = RecurrentSegmentGraph(x, cache, 1, 2, counted, experts, capture_stream=stream, warmed=True)
    assert len(calls) == 1
    assert second.replay(x).tolist() == [26, 26]
    assert original.cumulative_length_linear.item() == 6
    first.replay(x)
    assert original.cumulative_length_linear.item() == 7
    assert fixed.cumulative_length_linear.item() == 3
    assert experts.hits == 8


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
def test_integer_expert_matches_dequantized_int8_reference() -> None:
    from mini_pd_engine.gguf_quant import decode_blocks
    from mini_pd_engine.qwen4_int8 import integer_projection

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151 integer dot product")
    torch.manual_seed(981)
    x = torch.randn((1, 512), device="cuda", dtype=torch.bfloat16)
    grouped = x.float().reshape(-1, 32)
    maximum = grouped.abs().amax(-1, keepdim=True)
    quantized_x = ((grouped.abs() * 127 / maximum + 0.5).floor() * grouped.sign() * (maximum / 127)).reshape(-1)
    packed = torch.randint(256, (2, 12, 2, 144), dtype=torch.uint8, device="cuda")
    packed[..., :4] = torch.tensor([0, 35, 0, 32], dtype=torch.uint8, device="cuda")
    routing = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32, device="cuda")
    output = torch.empty((2, 12), device="cuda")
    integer_projection(x, packed.flatten(1), routing, output)
    expected = torch.stack([
        decode_blocks(packed[i], 12).reshape(12, 512) @ quantized_x for i in (1, 0)
    ])
    torch.testing.assert_close(output, expected, atol=0.0002, rtol=0.00004)

    projections = torch.randn((2, 1024), device="cuda", dtype=x.dtype)
    gate, up = projections.chunk(2, dim=-1)
    activated = (torch.nn.functional.silu(gate) * up).float().reshape(2, -1, 32)
    maximum = activated.abs().amax(-1, keepdim=True)
    quantized = (activated.abs() * 127 / maximum + 0.5).floor() * activated.sign() * (maximum / 127)
    integer_projection(projections, packed.flatten(1), routing, output, shared=False, fused_swiglu=True)
    expected = torch.stack([
        decode_blocks(packed[i], 12).reshape(12, 512) @ quantized[j].flatten() for j, i in enumerate((1, 0))
    ])
    torch.testing.assert_close(output, expected, atol=0.0002, rtol=0.00004)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(("rows", "width"), [(7, 512), (8193, 2048), (2048, 4096)])
def test_integer_q8_projection_matches_dequantized_int8_reference(rows: int, width: int) -> None:
    from mini_pd_engine.qwen4_int8 import integer_q8_projection

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151 integer dot product")
    torch.manual_seed(981)
    x = torch.randn((1, width), device="cuda", dtype=torch.bfloat16)
    grouped = x.float().reshape(-1, 32)
    maximum = grouped.abs().amax(-1, keepdim=True)
    quantized_x = ((grouped.abs() * 127 / maximum + 0.5).floor() * grouped.sign() * (maximum / 127)).reshape(-1)
    codes = torch.randint(-127, 128, (rows, width), dtype=torch.int8, device="cuda")
    factors = torch.rand((rows, width // 32), device="cuda").half() / 127
    output = torch.empty(rows, device="cuda")
    integer_q8_projection(x, codes, factors, output)
    dense = (codes.float().reshape(rows, width // 32, 32) * factors.float()[..., None]).reshape(rows, width)
    torch.testing.assert_close(output, dense @ quantized_x, atol=0.0001, rtol=0.00004)
    integer_q8_projection(torch.zeros_like(x), codes, factors, output)
    assert output.count_nonzero().item() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible GPU")
@pytest.mark.parametrize("gemv", [False, True])
def test_fused_hyper_connection_preserves_branch_gates_and_prefill(gemv: bool) -> None:
    from mini_pd_engine.qwen4_hyper import FusedHyperConnection

    class Hyper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hc_count, self.hidden_size = 4, 128
            self.hc_norm = nn.Module()
            self.hc_norm.eps = 1e-6
            self.hc_norm.weight = nn.Parameter(torch.randn(512) * 0.1)
            self.input_mix_weight_down = nn.Linear(512, 32, bias=False)
            self.input_mix_weight_up = nn.Linear(32, 512, bias=False)
            self.block_inject_weight = nn.Linear(512, 4, bias=False)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            xf = x.float().unflatten(-1, (4, 128))
            normalized = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.hc_norm.eps)
            norm = (normalized.flatten(-2) * (1 + self.hc_norm.weight.float())).to(x.dtype)
            rank = torch.nn.functional.silu(self.input_mix_weight_down(norm) / 4)
            mix = self.input_mix_weight_up(rank).sigmoid()
            out = (mix * norm).unflatten(-1, (4, 128)).mean(-2)
            return out, x, 2 * (self.block_inject_weight(norm) / 4).sigmoid()

    reference = Hyper().to(device="cuda", dtype=torch.bfloat16)
    fused = FusedHyperConnection(reference, bf16_gemv=gemv)
    for length in (1, 3):
        hidden = torch.randn((1, length, 512), device="cuda", dtype=torch.bfloat16)
        expected = reference(hidden)
        actual = fused(hidden)
        assert actual[1] is hidden
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.012)
    contribution = torch.randn_like(actual[0][:, :1])
    weights = torch.rand_like(actual[2][:, :1])
    residual = hidden[:, :1].contiguous()
    combined = residual + (contribution.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    expected = fused(combined)
    actual = fused(residual, injection=(contribution, weights))
    for count in (0, 4):
        with pytest.raises(ValueError, match="single contiguous"):
            fused(residual.expand(1, count, -1), injection=(contribution, weights))
    for left, right in zip(actual, expected, strict=True):
        assert torch.equal(left.view(torch.int16), right.view(torch.int16))
    if gemv:
        block = torch.randn((1, 4, 512), device="cuda", dtype=torch.bfloat16)
        rows = [fused(row) for row in block.split(1, 1)]
        for i, part in enumerate(fused(block, verify=True)):
            assert torch.equal(part, torch.cat([row[i] for row in rows], dim=1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible GPU")
@pytest.mark.parametrize("normalize", [False, True])
@torch.inference_mode()
def test_single_token_router_preserves_selection_and_scores(normalize: bool) -> None:
    from mini_pd_engine.qwen4 import SingleTokenRouter

    class Router(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hidden_dim = 2048
            self.top_k = 8
            self.norm_topk_prob = normalize
            self.weight = nn.Parameter(torch.randn((256, 2048)) / 32)

        def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            logits = torch.nn.functional.linear(hidden, self.weight)
            values, indices = logits.softmax(-1, dtype=torch.float32).topk(self.top_k, dim=-1)
            if self.norm_topk_prob:
                values /= values.sum(-1, keepdim=True)
            return logits, values.to(logits.dtype), indices

    torch.manual_seed(12)
    reference = Router().to(device="cuda", dtype=torch.bfloat16).eval()
    optimized = SingleTokenRouter(reference).eval()
    for length in (1, 3):
        hidden = torch.randn((length, 2048), device="cuda", dtype=torch.bfloat16)
        logits, scores, ids = optimized(hidden)
        expected_logits, expected_scores, expected_ids = reference(hidden)
        torch.testing.assert_close(logits, expected_logits, atol=0.001, rtol=0.008)
        actual_sorted = ids.sort(dim=-1)
        expected_sorted = expected_ids.sort(dim=-1)
        torch.testing.assert_close(
            scores.gather(-1, actual_sorted.indices), expected_scores.gather(-1, expected_sorted.indices),
            atol=0.001, rtol=0.008,
        )
        torch.testing.assert_close(actual_sorted.values, expected_sorted.values, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Triton requires a GPU")
def test_single_token_router_breaks_cutoff_ties_by_expert_id() -> None:
    from mini_pd_engine.qwen4_q4k import single_token_topk

    logits = torch.zeros((1, 256), device="cuda", dtype=torch.bfloat16)
    scores, ids = single_token_topk(logits, 8, normalize=True)
    assert ids.flatten().tolist() == list(range(8))
    torch.testing.assert_close(scores, torch.full_like(scores, 1 / 8), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible GPU")
def test_residual_injection_preserves_bfloat16_rounding() -> None:
    from mini_pd_engine.qwen4_hyper import inject_residual

    block = torch.randn((1, 1, 409), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn((1, 1, 1636), device="cuda", dtype=torch.bfloat16)
    weights = torch.rand((1, 1, 4), device="cuda", dtype=torch.bfloat16)
    expected = residual + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    torch.testing.assert_close(inject_residual(block, residual, weights), expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible GPU")
def test_fused_gdn_gates_match_linear_projections() -> None:
    from mini_pd_engine.qwen4_gdn import decode_gates

    hidden = torch.randn((1, 1, 2048), device="cuda", dtype=torch.bfloat16)
    alpha, beta = (torch.randn((32, 2048), device="cuda", dtype=hidden.dtype) / 32 for _ in range(2))
    bias = torch.randn((32,), device="cuda", dtype=hidden.dtype)
    decay = torch.linspace(-2, 2, 32, device="cuda")
    g, b = decode_gates(hidden, alpha, beta, bias, decay)
    ref_g = -decay.exp() * torch.nn.functional.softplus(torch.nn.functional.linear(hidden, alpha).float() + bias)
    ref_b = torch.nn.functional.linear(hidden, beta).sigmoid()
    torch.testing.assert_close(g, ref_g, atol=0.001, rtol=0.005)
    torch.testing.assert_close(b, ref_b, atol=0.001, rtol=0.005)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible GPU")
def test_fused_gdn_convolution_advances_state_with_reference_math() -> None:
    from mini_pd_engine.qwen4_gdn import decode_convolution

    channels = 131
    x = torch.randn((1, channels, 1), device="cuda", dtype=torch.bfloat16)
    state = torch.randn((1, channels, 4), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((channels, 1, 4), device="cuda", dtype=torch.bfloat16)
    ref = state.clone()
    for _ in range(4):
        ref = torch.cat((ref[..., 1:], x), dim=-1)
        expected = torch.nn.functional.silu(torch.nn.functional.conv1d(ref, weight, groups=channels))
        output = decode_convolution(x, state, weight)
        torch.testing.assert_close(state, ref, atol=0, rtol=0)
        torch.testing.assert_close(output, expected, atol=0.003, rtol=0.012)
        x = -x


def test_host_ple_hash_preserves_signed_remainder_and_eos() -> None:
    from mini_pd_engine.qwen4 import ple_row_ids

    eos = 9
    sizes = (31, 37, 41, 43)
    offsets = (0, 31, 68, 109)
    multipliers = ((1 << 61) + 43, (1 << 60) + 211, (1 << 62) + 5)
    for history, shifted in (([7], [7, 9, 9]), ([3, 9, 5], [5, 9, 9]),
                             ([9, 4, 5, 7], [7, 5, 4]), ([2, 5, 9], [9, 5, 2])):
        mixed = torch.tensor(shifted[0], dtype=torch.long) * multipliers[0]
        expected = []
        for position in (1, 2):
            mixed = mixed ^ (torch.tensor(shifted[position], dtype=torch.long) * multipliers[position])
            expected.extend(int(mixed.remainder(sizes[i])) + offsets[i]
                            for i in range(2 * (position - 1), 2 * position))
        assert ple_row_ids(history, eos, multipliers, sizes, offsets) == expected


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(("rows", "width"), [(8192, 256), (2048, 512), (512, 2048), (1024, 2048),
                                             (260, 8192), (256, 8192), (2048, 4096)])
def test_wave_projection_matches_ordered_fp32_and_torch(rows: int, width: int) -> None:
    from mini_pd_engine.qwen4_int8 import integer_q8_projection

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151 wave reduction order")
    rng = torch.Generator(device="cuda").manual_seed(139 + rows)
    codes = torch.randint(-128, 128, (rows, width), generator=rng, device="cuda", dtype=torch.int8)
    factors = torch.randn((rows, width // 32), generator=rng, device="cuda", dtype=torch.float16) / 128
    for tokens in (0, 1, 4):
        x = torch.randn((tokens, width), generator=rng, device="cuda", dtype=torch.bfloat16)
        x[..., :32] = 0
        expected = torch.empty((tokens, rows), device="cuda", dtype=torch.float32)
        actual = torch.empty_like(expected)
        integer_q8_projection(x, codes, factors, expected)
        for hint in (("", ".cg") if width == 4096 else ("",)):
            integer_q8_projection(x, codes, factors, actual, wave=True, group_weight_cache=hint)
            assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
        if tokens == 1:
            groups = x.float().reshape(-1, 32)
            maximum = groups.abs().amax(-1, keepdim=True)
            divisor = torch.where(maximum > 0, maximum, 1)
            quant = (groups.abs() * 127 / divisor + 0.5).floor() * groups.sign()
            dense = codes.float().reshape(rows, -1, 32) * factors.float().unsqueeze(-1)
            reference = dense.flatten(1) @ (quant * (maximum / 127)).flatten()
            torch.testing.assert_close(actual[0], reference, atol=0.0002, rtol=0.00004)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@torch.inference_mode()
def test_resident_mlp_reuses_q8_activations_and_preserves_order() -> None:
    from mini_pd_engine.qwen4_q4k import packed_expert_forward, resident_routing
    from mini_pd_engine.qwen4_q8 import JoinedSharedExpert, Q8Projection
    from mini_pd_engine.qwen4_sparse_graph import decode_mlp

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    rng = torch.Generator(device="cuda").manual_seed(375)
    packed = torch.randint(0, 256, (8, 1024 * 8 + 2048 * 2, 144), generator=rng, device="cuda", dtype=torch.uint8)
    factors = packed[..., :4].view(torch.float16)
    factors.copy_(torch.rand(factors.shape, generator=rng, device="cuda") / 8192)

    def projection(rows: int, width: int) -> Q8Projection:
        codes = torch.randint(-127, 128, (rows, width), generator=rng, device="cuda", dtype=torch.int8)
        scales = torch.rand((rows, width // 32), generator=rng, device="cuda", dtype=torch.float16) / 1024
        proj = Q8Projection(codes, scales)
        proj.integer_activations = True
        return proj

    ref = nn.Module()
    ref.gate_proj = projection(512, 2048)
    ref.up_proj = projection(512, 2048)
    ref.down_proj = projection(2048, 512)
    ref.act_fn = torch.nn.functional.silu
    shared = JoinedSharedExpert(ref)
    shared.joined.wave_decode = True
    weights = torch.randn((1, 2048), generator=rng, device="cuda", dtype=torch.bfloat16) / 64
    slab = packed.flatten(1)
    experts = SimpleNamespace(
        layer=0, activation_bits="all", device_routing=True, tune_rows=True,
        packed=SimpleNamespace(resident_experts=8, slab=slab, hits=0), down=SimpleNamespace(shape=(8, 2048, 512)),
    )
    for i in range(10):
        x = torch.randn((1, 2048), generator=rng, device="cuda", dtype=torch.bfloat16)
        if not i:
            x.zero_()
        scores = torch.rand((1, 8), generator=rng, device="cuda").bfloat16()
        routes = torch.randperm(8, generator=rng, device="cuda").view(1, 8)
        mlp = SimpleNamespace(
            gate=lambda _: (None, scores, routes), experts=experts, shared_expert=shared,
            shared_expert_gate=SimpleNamespace(weight=weights),
        )
        routed = packed_expert_forward(
            x, slab, resident_routing(routes, 0), scores, 512, activation_bits="all", tune_rows=True,
        )
        gate = torch.zeros(1)
        # A sequential FP32 FMA reference, including the final BF16 cast.
        for product in (x.cpu().float() * weights.cpu().float()).flatten():
            gate.add_(product)
        shared_ref = ref.down_proj(ref.act_fn(ref.gate_proj(x)) * ref.up_proj(x))
        expected = routed + shared_ref * gate.cuda().bfloat16().sigmoid()
        actual = decode_mlp(mlp, x.view(1, 1, 2048))
        assert torch.equal(actual.view(1, -1).view(torch.int16), expected.view(torch.int16))
        residual = torch.randn((1, 1, 8192), generator=rng, device="cuda", dtype=x.dtype)
        inject = torch.rand((1, 1, 4), generator=rng, device="cuda", dtype=x.dtype)
        merged = decode_mlp(mlp, x.view(1, 1, 2048), injection=(residual, inject))
        if not i:
            for count in (0, 4):
                with pytest.raises(ValueError, match="single 2048-wide"):
                    decode_mlp(mlp, x.expand(count, -1), injection=(residual, inject))
        reference = residual + (expected[:, None, None, :] * inject.unsqueeze(-1)).flatten(-2)
        assert torch.equal(merged.view(torch.int16), reference.view(torch.int16))
    assert experts.packed.hits == 160


def test_projection_probe_rejects_missing_resident_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from profile_qwen4_traffic import profile_traffic

    model = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(layers=[])), experts=None)
    with pytest.raises(ValueError, match="positive"):
        profile_traffic(model, 0)
    with pytest.raises(ValueError, match="resident"):
        profile_traffic(model, 1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a visible GPU")
def test_projection_probe_counts_graph_replays(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from profile_qwen4_traffic import replay_ms

    value = torch.zeros(1, device="cuda")
    assert replay_ms(lambda: value.add_(1), 17) >= 0
    # Eager warmup, one untimed replay and seventeen timed graph replays.
    assert value.item() == 19
