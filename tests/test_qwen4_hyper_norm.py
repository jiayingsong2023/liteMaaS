"""Bitwise verification of the gfx1151 Hyper-Connection Prefill RMSNorm."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from mini_pd_engine.qwen4_hyper import HyperPrefillNorm, _hc_variance


class GroupedNorm(nn.Module):
    group_size = 2048
    eps = 1e-6

    def __init__(self, weight: torch.Tensor) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        groups = x.float().unflatten(-1, (4, 2048))
        scaled = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + self.eps)
        return (scaled.flatten(-2) * (1.0 + self.weight.float())).to(x.dtype)


def assert_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype and actual.shape == expected.shape
    assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))


@pytest.fixture
def norm() -> HyperPrefillNorm:
    if (not torch.version.hip or not torch.cuda.is_available()
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151"):
        pytest.skip("requires gfx1151")
    rng = torch.Generator(device="cuda").manual_seed(491)
    weight = torch.randn(8192, device="cuda", dtype=torch.bfloat16, generator=rng)
    weight[::4] = -1
    return HyperPrefillNorm(GroupedNorm(weight)).eval()


@pytest.mark.parametrize("length", [0, 1, 2, 3, 4, 7, 31, 64, 1533, 1535, 2048, 2049])
@torch.inference_mode()
def test_hc_prefill_bits(norm: HyperPrefillNorm, length: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(215 + length)
    x = torch.randn((1, length, 8192), device="cuda", dtype=torch.bfloat16, generator=rng)
    if length:
        x[0, 0].zero_()
        x[0, -1, 0::3] *= 1e-4
        x[0, -1, 1::3] *= 256
    expected = norm.reference(x)
    active = 4 <= length <= 2048
    with patch.object(norm, "_fused", wraps=norm._fused) as fused:
        assert_bits(norm(x), expected)
        assert fused.call_count == int(active)
    if active:
        variance = x.float().reshape(-1, 2048).square().mean(-1) + norm.eps
        assert_bits(_hc_variance(x, norm.eps), variance)


def test_hc_prefill_fallback(norm: HyperPrefillNorm) -> None:
    x = torch.randn(1, 8, 8192, device="cuda", dtype=torch.bfloat16)
    with patch.object(norm, "_fused", side_effect=AssertionError):
        assert_bits(norm(x), norm.reference(x))
        with torch.inference_mode():
            for other in (x[:, ::2], x.float(), x.expand(2, -1, -1).contiguous()):
                assert_bits(norm(other), norm.reference(other))
            norm.train()
            assert_bits(norm(x), norm.reference(x))
            norm.eval()
            norm.enabled = False
            assert_bits(norm(x), norm.reference(x))


@torch.inference_mode()
def test_hc_prefill_audit(norm: HyperPrefillNorm, monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_qwen4_decode import audit_hc_norm

    x = torch.zeros((1, 4, 8192), device="cuda", dtype=torch.bfloat16)
    original = HyperPrefillNorm._fused
    with audit_hc_norm(1):
        norm(x)
        norm(x[:, :3])
    with pytest.raises(RuntimeError, match="observed 1"), audit_hc_norm(2):
        norm(x)

    def change_bit(module: HyperPrefillNorm, input: torch.Tensor) -> torch.Tensor:
        value = original(module, input)
        value.view(torch.int16)[0, 0, 0] ^= 1
        return value

    with patch.object(HyperPrefillNorm, "_fused", change_bit):
        with pytest.raises(RuntimeError, match="changed 1 BF16"), audit_hc_norm(1):
            norm(x)
    assert HyperPrefillNorm._fused is original


@pytest.mark.parametrize("inject", [True, False])
@torch.inference_mode()
def test_hc_prefill_mixer_preserves_intermediate_and_output_bits(norm: HyperPrefillNorm, inject: bool) -> None:
    from types import SimpleNamespace

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from mini_pd_engine.qwen4_hyper import FusedHyperConnection

    config = SimpleNamespace(hc_count=4, hidden_size=2048, hc_lowrank=256, rms_norm_eps=norm.eps)
    reference = hf.Qwen4MoeTextGatedResidual(config, use_combine=inject).to(device="cuda", dtype=torch.bfloat16)
    reference.hc_norm.weight.copy_(norm.weight)
    x = torch.randn((1, 17, 8192), device="cuda", dtype=torch.bfloat16)
    expected_norm = reference.hc_norm(x)
    expected = reference(x)
    mixer = FusedHyperConnection(reference, prefill_norm=True).eval()
    assert_bits(mixer.reference.hc_norm(x), expected_norm)
    actual = mixer(x)
    if inject:
        for got, want in zip(actual, expected, strict=True):
            assert_bits(got, want)
    else:
        assert_bits(actual, expected)
