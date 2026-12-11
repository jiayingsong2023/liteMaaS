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
                assert input_ids.tolist() == [[3]]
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
