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


@torch.inference_mode()
def _check_grouped_projections(rank: int) -> None:
    from unittest.mock import patch

    device = torch.device("cuda", rank)
    qwen4.configure_qwen4_blas(device)
    rng = torch.Generator(device=device).manual_seed(684)
    base = 2
    raw = torch.randint(256, (base + 15, 12288, 144), device=device, dtype=torch.uint8, generator=rng)
    factors = torch.rand((*raw.shape[:2], 2), generator=rng, device=device).mul_(0.001).half()
    raw[..., :4] = factors.view(torch.uint8)
    slab = raw.flatten(1)
    expert = torch.tensor([4], device=device)
    zero = torch.zeros(1, dtype=torch.long, device=device)
    dense = decode_blocks(raw[base + 4], 12, dtype=torch.bfloat16)
    weights = dense.split((1024 * 2048, 2048 * 512))
    # Compare each projection before activation and accumulation can hide a difference.
    for down, weight in enumerate(weights):
        k, n = (512, 2048) if down else (2048, 1024)
        x = torch.randn((383, k), dtype=torch.bfloat16, generator=rng, device=device)
        y = x.new_empty((383, n))
        for size in range(1, 384):
            ends = torch.tensor([size], device=device)
            expected = x[:size] @ weight.view(n, k).T
            for low in (False, True) if size in (1, 32, 33, 383) else (False,):
                y.fill_(float("nan"))
                qwen4_prefill._project_group(
                    x, y, slab, expert, ends, zero, zero, base, 32 if size <= 32 else 383,
                    down=bool(down), low_registers=low,
                )
                assert torch.equal(y[:size].view(torch.int16), expected.view(torch.int16)), (down, size, low)
                assert y[size:].isnan().all()

    # Seven large experts interleave with eight experts crossing both size boundaries.
    amounts = torch.tensor([1, 31, 32, 33, 383, 384, 385, 799], device=device)
    extra = (torch.arange(8, device=device) * 2).repeat_interleave(amounts, output_size=2048)
    common = torch.arange(1, 15, 2, device=device).expand(2048, -1)
    ids = torch.cat((common, extra[:, None]), dim=1)
    ids = ids.gather(1, torch.rand(ids.shape, generator=rng, device=device).argsort(dim=1))
    hidden = torch.randn((2048, 2048), dtype=torch.bfloat16, generator=rng, device=device)
    scores = torch.rand(ids.shape, generator=rng, device=device).softmax(-1).bfloat16()
    original = hidden.clone()
    for length in (0, 2, 32, 2048):
        args = (hidden[:length], ids[:length], scores[:length], slab, base, 512)
        expected = qwen4_prefill.packed_expert_prefill(*args, pair_experts=True)
        with patch.object(qwen4_prefill, "unpack_experts", wraps=qwen4_prefill.unpack_experts) as unpack:
            actual = qwen4_prefill.packed_expert_prefill(*args, pair_experts=True, grouped=True)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        if length == 2048:
            assert torch.cat([call.args[1] for call in unpack.call_args_list]).tolist() == [
                1, 3, 5, 7, 9, 10, 11, 12, 13, 14,
            ]
        else:
            unpack.assert_not_called()
    assert torch.equal(hidden, original)


@pytest.mark.skipif(not torch.cuda.is_available() or not torch.version.hip, reason="requires ROCm")
def test_grouped_projections_match_pinned_rocblas() -> None:
    if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151":
        pytest.skip("requires gfx1151")
    # The policy must be pinned before the first GPU BLAS handle is created.
    torch.multiprocessing.spawn(_check_grouped_projections, nprocs=1)
