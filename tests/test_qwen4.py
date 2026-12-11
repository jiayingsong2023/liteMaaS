from types import SimpleNamespace

import pytest
import torch
from torch import nn

from mini_pd_engine.qwen4 import DiskExperts, ExpertCache, ReferenceModel, generate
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
                assert input_ids.tolist() == [[1, 2]]
                logits = torch.tensor([[[0, 1, 2, 3]]])
            else:
                assert input_ids.tolist() == [[3]]
                logits = torch.tensor([[[2, 1, 0, 0]]])
            return SimpleNamespace(logits=logits, past_key_values=self)

    model = ReferenceModel(FakeModel(), SimpleNamespace(device=torch.device("cpu")), ExpertCache(0), frozenset({0}))
    with pytest.raises(ValueError, match="context"):
        generate(model, [], 1)
    with pytest.raises(ValueError, match="context"):
        generate(model, [1] * 4096, 1)
    result = generate(model, [1, 2], 3)
    assert result["output_ids"] == [3, 0]
    assert result["finish_reason"] == "stop"
