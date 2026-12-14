"""Qwen4 Hyper-Connection branch mixing and residual injection on gfx1151."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from mini_pd_engine import qwen4_hyper as hyper


@pytest.fixture
def rng() -> torch.Generator:
    if (not torch.version.hip or not torch.cuda.is_available()
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151"):
        pytest.skip("requires gfx1151")
    return torch.Generator(device="cuda").manual_seed(991)


def assert_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("tokens", [4, 7, 1533, 1535, 2048])
@torch.inference_mode()
def test_prefill_branch_rounding(rng: torch.Generator, tokens: int) -> None:
    def rand(width: int) -> torch.Tensor:
        return torch.randn((1, tokens, width), device="cuda", dtype=torch.bfloat16, generator=rng)

    norm, scores, block, weights = rand(8192), rand(8192), rand(2048), rand(4)
    # Cancellation distinguishes sequential FP32 accumulation from a reduction tree.
    scores[:, 0].zero_()
    norm[0, 0].view(4, -1)[:, 0] = norm.new_tensor([2**26, 2, -(2**26), 2])
    norm[0, 0].view(4, -1)[:, 1] = -0.0
    expected = (scores.sigmoid() * norm).unflatten(-1, (4, 2048)).mean(-2)
    assert_bits(hyper._launch_mix(norm, scores), expected)
    expected = norm + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
    with patch.object(hyper, "_launch_inject", wraps=hyper._launch_inject) as launch:
        assert_bits(hyper._add_block(block, norm, weights), expected)
        launch.assert_called_once()


@torch.inference_mode()
def test_all_finite_bf16_gates(rng: torch.Generator) -> None:
    # Put every finite score in one branch with unit input. Silence the other three.
    bits = torch.arange(-32768, 32768, dtype=torch.int16, device="cuda")
    scores = torch.zeros((1, 32, 4, 2048), device="cuda", dtype=torch.bfloat16)
    scores[:, :, 0] = bits.view(torch.bfloat16).nan_to_num().view(32, 2048)
    norm = torch.zeros_like(scores)
    norm[:, :, 0] = 1
    actual = hyper._launch_mix(norm.flatten(-2), scores.flatten(-2))
    assert_bits(actual, (scores.sigmoid() * norm).mean(-2))


@torch.inference_mode()
def test_injection_local_fallback(rng: torch.Generator) -> None:
    x = torch.randn((1, 7, 8192), device="cuda", dtype=torch.bfloat16, generator=rng)
    with patch.object(hyper, "_launch_inject", side_effect=AssertionError):
        for block, weights in ((x[..., ::4], x[..., :4].contiguous()), (x[..., :2048].contiguous(), x[..., :4])):
            assert_bits(hyper._add_block(block, x, weights), x + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2))


@torch.inference_mode()
def test_flow_audit_counts_and_corruption(rng: torch.Generator, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_qwen4_decode import audit_hc_flow

    x = torch.randn((1, 4, 8192), device="cuda", dtype=torch.bfloat16, generator=rng)
    weights = x[..., :4].contiguous()
    inject = hyper._launch_inject

    def run() -> None:
        block = hyper._launch_mix(x, x)
        hyper._add_block(block, x, weights)

    def corrupt(block: torch.Tensor, residual: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        value = inject(block, residual, gates)
        value.view(torch.int16)[0, 0, 0] ^= 1
        return value

    with audit_hc_flow(1, 1):
        run()
    with pytest.raises(RuntimeError, match="observed"), audit_hc_flow(1, 2):
        run()
    with patch.object(hyper, "_launch_inject", corrupt):
        with pytest.raises(RuntimeError, match="changed 1 BF16"), audit_hc_flow(1, 1):
            run()
    assert hyper._launch_inject is inject


class FallbackLayer(nn.Module):
    def forward(self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
                **kwargs: object) -> torch.Tensor:
        return hidden_states


def test_layer_fallback(rng: torch.Generator) -> None:
    layer = hyper.HyperPrefillLayer(FallbackLayer()).eval()
    x = torch.randn((1, 2049, 8192), device="cuda", dtype=torch.bfloat16, generator=rng)
    embeddings = (x, x)
    short = x[:, :4]
    assert layer(short, embeddings) is short  # Gradients enabled.
    with torch.inference_mode():
        for other in (x[:, :0], x[:, :1], x[:, :2], x[:, :3], x, x[:, ::2], short.float(), short.expand(2, -1, -1)):
            assert layer(other, embeddings) is other
        cache = object()
        with patch.object(layer.reference, "forward", wraps=layer.reference.forward) as fallback:
            assert layer(short, embeddings, past_key_values=cache) is short
            assert fallback.call_args.kwargs["past_key_values"] is cache
            assert "cache" not in fallback.call_args.kwargs
            layer(x, embeddings, cache=cache)
            assert fallback.call_args.kwargs["cache"] is cache
        layer.train()
        assert layer(short, embeddings) is short
        layer.eval()
        layer.prefill_inject = False
        assert layer(short, embeddings) is short


@pytest.mark.parametrize("linear", [True, False])
@torch.inference_mode()
def test_layer_matches_hf_and_advances_cache_once(rng: torch.Generator, linear: bool) -> None:
    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    cache: list[str] = []
    ids = torch.arange(7, device="cuda")
    conv_mask, attn_mask = ids > 0, ids > 1
    x = torch.randn((1, 7, 8192), device="cuda", dtype=torch.bfloat16, generator=rng)
    positions = (x, x)

    class PLE(nn.Module):
        def forward(self, x: torch.Tensor, token_ids: torch.Tensor, cache: list[str],
                    conv_mask: torch.Tensor, marker: int) -> torch.Tensor:
            assert token_ids is ids and marker == 17 and conv_mask is not attn_mask
            cache.append("ple")
            return x * 0.5

    class Mixer(nn.Module):
        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            return x[..., :2048].contiguous(), x, x[..., -4:].contiguous()

    class Attention(nn.Module):
        def forward(self, x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor] | None = None, *,
                    attention_mask: torch.Tensor, cache: list[str], marker: int) -> torch.Tensor | tuple[torch.Tensor, None]:
            assert marker == 17 and attention_mask is (conv_mask if linear else attn_mask)
            assert rotary is (None if linear else positions)
            cache.append("attn")
            return x if linear else (x, None)

    # Use the exact overlay forward on small deterministic child modules.
    ref = hf.Qwen4MoeTextDecoderLayer.__new__(hf.Qwen4MoeTextDecoderLayer)
    nn.Module.__init__(ref)
    ref.layer_type = "linear_attention" if linear else "full_attention"
    setattr(ref, "linear_attn" if linear else "self_attn", Attention())
    ref.ple, ref.mlp = PLE(), nn.SiLU()
    ref.attn_hyper_connection, ref.mlp_hyper_connection = Mixer(), Mixer()
    layer = hyper.HyperPrefillLayer(ref).eval()
    assert hasattr(layer, "linear_attn") == linear and hasattr(layer, "self_attn") != linear
    expected = ref(x, positions, attn_mask, conv_mask, cache, ids, marker=17)
    assert cache == ["ple", "attn"]
    cache.clear()
    with patch.object(hyper, "_launch_inject", wraps=hyper._launch_inject) as launch:
        actual = layer(x, positions, attn_mask, conv_mask, cache, ids, marker=17)
        assert launch.call_count == 2
    assert cache == ["ple", "attn"]
    assert_bits(actual, expected)


def test_comparison_isolates_hc_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from run_qwen4_decode import prefill_stages

    earlier = ("experts", "qsa", "split", "grouped", "gdn", "hc")
    assert prefill_stages("hc-flow", False) == earlier
    assert prefill_stages("hc-flow", True) == (*earlier, "hc-flow")
    for index, comparison in enumerate(earlier):
        assert prefill_stages(comparison, False) == earlier[:index]
        assert prefill_stages(comparison, True) == earlier[:index + 1]
