"""Bitwise gates for resident Qwen4 expert Prefill and its audit trail."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch.nn import functional as F

from mini_pd_engine import qwen4, qwen4_prefill, qwen4_qsa
from mini_pd_engine.gguf_quant import decode_blocks


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
@pytest.mark.parametrize("length", [0, 1, 2, 31, 1533, 2048, 2049])
@torch.inference_mode()
def test_expert_pairs_match_ordered_torch(
    length: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    rng = torch.Generator(device="cuda").manual_seed(113 + length)
    width, intermediate = (2048, 512) if length in (31, 2048) else (256, 256)
    base = 2
    blocks = 3 * width * intermediate // 256
    raw = torch.randint(0, 256, (base + 9, blocks, 144), generator=rng, device="cuda", dtype=torch.uint8)
    raw[..., :4] = torch.tensor([0, 20, 0, 19], device="cuda", dtype=torch.uint8)
    hidden = torch.randn((length, width), generator=rng, device="cuda", dtype=torch.bfloat16)
    original = hidden.clone()
    # Eight routes per token, with a rare ninth expert in the final singleton batch.
    ids = torch.rand((length, 8), generator=rng, device="cuda").argsort(dim=1)
    if length > 1:
        ids[-1, 3] = 8
    scores = torch.randn((length, 8), generator=rng, device="cuda").softmax(-1).bfloat16()
    expected = torch.zeros_like(hidden)
    weights = decode_blocks(raw, 12, dtype=torch.bfloat16).view(base + 9, -1)
    for expert in range(9):
        token, route = torch.where(ids == expert)
        if not token.numel():
            continue
        up, down = weights[base + expert].split([2 * intermediate * width, intermediate * width])
        gate, value = F.linear(hidden[token], up.view(-1, width)).chunk(2, dim=-1)
        projected = F.linear(F.silu(gate) * value, down.view(width, intermediate))
        expected.index_add_(0, token, projected * scores[token, route, None])
    batches: list[int] = []
    unpack = qwen4_prefill.unpack_experts

    def record(slab: torch.Tensor, experts: torch.Tensor, layer_base: int) -> torch.Tensor:
        batches.append(experts.numel())
        return unpack(slab, experts, layer_base)

    monkeypatch.setattr(qwen4_prefill, "unpack_experts", record)
    actual = qwen4_prefill.packed_expert_prefill(
        hidden, ids, scores, raw.flatten(1), base, intermediate, pair_experts=True,
    )
    if 1 < length <= 2048:
        assert batches == [2, 2, 2, 2, 1]
    else:
        assert batches == ([] if length == 0 else [8] if length == 1 else [8, 1])
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    assert torch.equal(hidden, original)


def test_prefill_audit_captures_cache_before_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_qwen4_decode import capture_prefill

    logits = torch.tensor([[[1.0, 2.0]]])
    keys = torch.tensor([3.5], dtype=torch.bfloat16)
    indices = torch.tensor([[3, 0, 2]], dtype=torch.int32)

    def prefill() -> tuple[torch.Tensor, Any]:
        qwen4_qsa.indexed_prefill_attention(keys, keys, keys, indices, 1.0)
        return logits, SimpleNamespace(layers=[SimpleNamespace(keys=keys)])

    def digest(tensor: torch.Tensor) -> str:
        return sha256(tensor.view(torch.uint8).numpy().tobytes()).hexdigest()

    original = digest(keys)
    monkeypatch.setattr(qwen4, "prefill_prompt", prefill)
    monkeypatch.setattr(qwen4_qsa, "indexed_prefill_attention", lambda *args: keys)
    with capture_prefill() as audit:
        qwen4.prefill_prompt()
        keys.zero_()
    assert audit["first_logits"] == digest(logits)
    assert audit["cache"]["0.keys"] == ("torch.bfloat16", [1], original)
    assert audit["prefill_qsa"] == {"calls": 1, "sha256": digest(indices)}
    assert qwen4.prefill_prompt is prefill
