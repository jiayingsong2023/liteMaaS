"""Greedy suffix verification, rollback and single-row projection parity."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from mini_pd_engine.qwen4 import ExpertCache, ReferenceModel, draft_suffix, generate
from mini_pd_engine.qwen4_graph import SegmentedDecode


def test_suffix_is_bounded_and_allows_overlap() -> None:
    assert draft_suffix([], 4) == []
    assert draft_suffix([1] * 8, 4) == []
    assert draft_suffix([1] * 9, 4) == [1, 1, 1]
    assert draft_suffix([1, 2] * 5, 4) == [1, 2, 1]
    assert draft_suffix([1] * 8 + [3, 4, 5] + [1] * 8, 4) == [3, 4, 5]
    assert draft_suffix([1] * 8 + [2] * 256 + [1] * 8, 4) == []


class _Segments:
    """Verify the cache and history at every scalar and speculative call."""

    short = None

    def __init__(self, expected: list[int]) -> None:
        self.expected = expected
        self.cursor = torch.zeros((), dtype=torch.long)

    def supports_sparse(self, prompt: int, limit: int) -> bool:
        return True

    def begin_request(self, cache: Any) -> None:
        self.cursor.zero_()

    def checkpoint(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [(self.cursor, self.cursor.clone())]

    def verifier(self, width: int) -> "_Segments":
        assert width == 4
        return self

    def step(
        self, ids: torch.Tensor, cache: Any, position: int, *, ple_history: list[int], **kwargs: Any,
    ) -> torch.Tensor:
        start = int(self.cursor)
        width = ids.shape[1]
        assert position == start + 1
        assert ple_history == [5] + self.expected[:start] + ids[0].tolist()
        assert ids[0, 0] == self.expected[start]
        assert start + width < len(self.expected)
        self.cursor.add_(width)
        tokens = self.expected[start + 1:start + width + 1]
        return torch.nn.functional.one_hot(torch.tensor([tokens]), 8)


@pytest.mark.parametrize("stop", [None, 9, 10, 11, 12, 17, 24])
def test_greedy_verification_retries_from_committed_prefix_and_respects_eos(
    monkeypatch: pytest.MonkeyPatch, stop: int | None,
) -> None:
    expected = [1] * 25
    if stop is not None:
        expected[stop] = 0
    segments = _Segments(expected)
    model = ReferenceModel(
        SimpleNamespace(config=SimpleNamespace(vocab_size=8)), SimpleNamespace(device=torch.device("cpu")),
        ExpertCache(0), frozenset({0}), sparse_segments=segments, host_ple=True, supports_verification=True,
    )

    def prefill(*args: Any) -> tuple[torch.Tensor, object]:
        return torch.nn.functional.one_hot(torch.tensor([[1]]), 8), object()

    monkeypatch.setattr("mini_pd_engine.qwen4.prefill_prompt", prefill)
    with pytest.raises(ValueError, match="verification"):
        generate(replace(model, supports_verification=False), [5], 25, verify_tokens=4)
    with pytest.raises(ValueError, match="verification"):
        generate(model, [5], 25, verify_tokens=4, replay_ids=[1] * 24, ignore_eos=True)
    result = generate(model, [5], 25, context_tokens=26, verify_tokens=4)
    assert result["output_ids"] == expected[:stop + 1 if stop is not None else 25]
    assert result["finish_reason"] == ("stop" if stop is not None else "length")
    assert len(result["token_ns"]) == len(result["output_ids"]) == int(segments.cursor) + 1
    stats = result["verification"]
    if stop in (9, 10, 11):
        assert stats == {"width": 4, "attempted": 1, "accepted": 0}
    if stop is None:
        assert stats == {"width": 4, "attempted": 4, "accepted": 4}
    for limit in (9, 10, 11, 12):
        short = generate(model, [5], limit, ignore_eos=True, verify_tokens=4)
        assert short["output_ids"] == expected[:limit]
        assert short["verification"]["attempted"] == 0


def test_checkpoint_preserves_graph_addresses_and_all_mutable_history() -> None:
    body = SimpleNamespace(layers=[])
    segments = SegmentedDecode(SimpleNamespace(model=body), None, {}, replay=True, sparse_capacity=4096)
    data = [torch.tensor([i]) for i in range(6)]
    layer = SimpleNamespace(conv_states=data[:3], recurrent_states=[data[3]], cumulative_length_linear=data[4])
    segments.graphs[0] = SimpleNamespace(layers=[(0, layer)])
    segments.sparse[1] = SimpleNamespace(tail=data[5])
    assert segments.verifier(4).source is segments.sparse
    assert segments.verifier(4) is segments.verifier(4)
    checkpoint = segments.checkpoint()
    for tensor in data:
        tensor.fill_(100)
    for state, saved in checkpoint:
        state.copy_(saved)
    assert [int(x) for x in data] == list(range(6))


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize(("rows", "width"), [(260, 8192), (8192, 2048), (2048, 4096)])
def test_verify_projection_preserves_each_row(rows: int, width: int) -> None:
    from mini_pd_engine.qwen4_hyper import bf16_hyper_projection, inject_residual
    from mini_pd_engine.qwen4_q8 import Q8Projection

    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    rng = torch.Generator(device="cuda").manual_seed(741)
    codes = torch.randint(-127, 128, (rows, width), generator=rng, device="cuda", dtype=torch.int8)
    scales = torch.rand((rows, width // 32), generator=rng, device="cuda", dtype=torch.float16) / 127
    projection = Q8Projection(codes, scales)
    x = torch.randn((1, 4, width), generator=rng, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="integer"):
        projection(x, verify=True)
    projection.integer_activations = True
    expected = torch.cat([projection(row) for row in x.split(1, 1)], dim=1)
    assert torch.equal(projection(x, verify=True), expected)
    assert projection(x[:, :0], verify=True).shape == (1, 0, rows)
    if rows == 260:
        weight = codes.bfloat16()
        projected = bf16_hyper_projection(x, weight)
        assert torch.equal(projected, torch.cat([bf16_hyper_projection(r, weight) for r in x.split(1, 1)], 1))
        torch.testing.assert_close(projected, torch.nn.functional.linear(x, weight), atol=1, rtol=0.008)
        gates = projected[..., :4].contiguous()
        block = x[..., :2048].contiguous()
        result = inject_residual(block, x, gates)
        torch.testing.assert_close(result, x + (block.unsqueeze(2) * gates.unsqueeze(-1)).flatten(2), atol=0, rtol=0)


def test_audit_forces_all_slots_and_digest_uses_committed_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    from hashlib import sha256

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_qwen4_decode import audit_drafts, capture_logits

    expected = list(range(256))
    propose = audit_drafts(expected)
    mismatches = set()
    for start in range(120):
        draft = propose(expected[:start], 4)
        for offset, token in enumerate(draft):
            if token != expected[start + offset]:
                mismatches.add((start % 4, offset))
    assert mismatches == {(tail, offset) for tail in range(4) for offset in range(3)}
    assert propose(expected[:120], 4) == [120, 121, 122]
    assert expected == list(range(256))

    def step(self: SegmentedDecode, ids: torch.Tensor, cache: Any, position: int) -> torch.Tensor:
        return ids.unsqueeze(-1).bfloat16()

    monkeypatch.setattr(SegmentedDecode, "step", step)
    committed = torch.tensor([[1, 2, 3, 4]])
    with capture_logits(True) as digest:
        SegmentedDecode.step(None, torch.zeros_like(committed), None, 10)
        for i, row in enumerate(committed.split(1, dim=1)):
            SegmentedDecode.step(None, row, None, 10 + i)
    raw = committed.bfloat16().view(torch.uint8).numpy().tobytes()
    assert digest == {"rows": 4, "sha256": sha256(raw).hexdigest()}


def test_scalar_segment_accepts_positional_graph_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    from mini_pd_engine import qwen4_hyper

    def mix(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return x, x, torch.ones_like(x)

    def inject(block: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        return residual + block * weights

    monkeypatch.setattr(qwen4_hyper, "inject_residual", inject)
    layer = SimpleNamespace(
        ple=None, attn_hyper_connection=mix, mlp_hyper_connection=mix,
        self_attn=lambda x, **kwargs: (x, None), mlp=torch.nn.Identity(),
    )
    model = SimpleNamespace(model=SimpleNamespace(layers=[layer]))
    segments = SegmentedDecode(model, None, {}, replay=True, fused_residuals=True)
    x = torch.tensor([[[1.0]]])
    assert torch.equal(segments._layer(0, x, None, None), 4 * x)
