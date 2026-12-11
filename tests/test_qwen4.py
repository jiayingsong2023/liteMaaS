from contextlib import contextmanager
from types import SimpleNamespace
from typing import Iterator

import pytest
import torch
from torch import nn

from mini_pd_engine.qwen4 import DiskExperts, ExpertCache, PackedExpertCache, ReferenceModel, generate
from mini_pd_engine.qwen4_weights import TensorRows, WeightSpec, materialize_weight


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
    for q, k, v, g, b in zip(query, key, value, decay, beta, strict=True):
        actual, current = recurrent_step(q, k, v, g, b, current)
        qf, kf = (t[:, 0].float().repeat_interleave(2, dim=1) for t in (q, k))
        qf = qf * torch.rsqrt(qf.square().sum(-1, keepdim=True) + 1e-6) / (128 ** 0.5)
        kf = kf * torch.rsqrt(kf.square().sum(-1, keepdim=True) + 1e-6)
        reference = reference * g[:, 0, :, None, None].exp()
        error = (v[:, 0].float() - (reference * kf[..., None]).sum(-2)) * b[:, 0, :, None].float()
        reference = reference + kf[..., None] * error[..., None, :]
        expected = (reference * qf[..., None]).sum(-2).unsqueeze(1).bfloat16()
        torch.testing.assert_close(current, reference, atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(actual, expected, atol=0.00025, rtol=0.009)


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
