"""Byte-level checks for the gfx1151 GDN Prefill path."""

import pytest
import torch

from mini_pd_engine import qwen4_gdn_prefill as gdn


@pytest.fixture(autouse=True)
def require_gfx1151() -> None:
    if (not torch.cuda.is_available() or not torch.version.hip
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151"):
        pytest.skip("requires gfx1151")


def assert_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert torch.equal(actual.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))


@pytest.mark.parametrize("length", [0, 1, 64, 65, 1533, 2048])
@torch.inference_mode()
def test_transpose_and_gated_norm(length: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(173)
    projected = torch.randn((1, length, 8192), device="cuda", dtype=torch.bfloat16, generator=rng)
    mixed = projected.transpose(1, 2)
    result = gdn.conv_channels_first(mixed)
    assert result.is_contiguous()
    assert_bits(result, mixed.contiguous())
    x, z = projected.view(-1, 128).chunk(2)
    weight = torch.randn(128, device="cuda", dtype=x.dtype, generator=rng)
    if length:
        x[0].zero_()
        z[0, :2] = torch.tensor([-100.0, 100.0], device=x.device)
    for eps in (1e-6, 1e-5):
        scaled = x.float() * torch.rsqrt(x.float().square().mean(-1, True) + eps)
        expected = ((weight * scaled.bfloat16()) * z.float().sigmoid()).bfloat16()
        assert_bits(gdn.gated_prefill_norm(x, z, weight, eps), expected)


@pytest.mark.parametrize("length", [0, 64, 1536, 2048])
@torch.inference_mode()
def test_pack_scaling_matches_torch(length: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(891)
    q, k, v = (
        torch.randn((1, 32, length, 128), device="cuda", dtype=torch.bfloat16, generator=rng).float()
        for _ in range(3)
    )
    q[..., -1:, :].zero_()
    beta = torch.rand(q.shape[:-1], device="cuda", generator=rng)
    scaled, unit, kb, vb = gdn._scale_packed(q, k, v, beta)
    q = q * torch.rsqrt((q * q).sum(-1, True) + 1e-6)
    k = k * torch.rsqrt((k * k).sum(-1, True) + 1e-6)
    assert_bits(scaled, q * (128 ** -0.5))
    assert_bits(unit, k)
    assert_bits(kb, k * beta.unsqueeze(-1))
    assert_bits(vb, v * beta.unsqueeze(-1))


@torch.inference_mode()
def test_direct_scan_keeps_outputs_and_stream_ownership(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = torch.Generator(device="cuda").manual_seed(950)
    graph = gdn.PairedPrefillScanGraph(optimize=True)
    saved = []
    state = None
    owner = torch.cuda.current_stream()
    other = torch.cuda.Stream()
    # Capture, reuse, shorter padded replay, partial tail, foreign stream, owner reuse.
    for length, stream in ((2048, owner), (2048, owner), (2024, owner), (1533, owner), (2048, other), (2048, owner)):
        q, k, v = (
            torch.randn((1, length, n, 128), device="cuda", dtype=torch.bfloat16, generator=rng)
            for n in (16, 16, 32)
        )
        decay = -torch.rand((1, length, 32), device="cuda", generator=rng)
        beta = torch.rand(decay.shape, device="cuda", dtype=torch.bfloat16, generator=rng)
        args = q, k, v, decay, beta, state
        expected = gdn.packed_reference_prefill(*args, scan_mode="paired-updates")
        direct = length == 2048 and stream == owner and graph.replays > 0
        stream.wait_stream(owner)
        with torch.cuda.stream(stream), monkeypatch.context() as patch:
            if direct:
                def no_staging(*args: object, **kwargs: object) -> None:
                    pytest.fail("full chunk copied through graph staging")
                patch.setattr(graph, "run", no_staging)
            actual = gdn.packed_reference_prefill(
                *args, scan_mode="paired-updates-graph", scan_graph=graph,
            )
        owner.wait_stream(stream)
        state = actual[1]
        saved.append((actual, expected))
    assert graph.replays == 4
    for actual, expected in saved:
        for got, want in zip(actual, expected, strict=True):
            assert_bits(got, want)


@torch.inference_mode()
def test_profile_excludes_unrelated_convolution_and_keeps_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path
    from types import SimpleNamespace
    from typing import Any

    hf = pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from transformers.cache_utils import DynamicCache

    from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from profile_qwen4_gdn_prefill import profile_gdn_prefill

    config = hf.Qwen4MoeTextConfig(
        hidden_size=128, num_hidden_layers=1, layer_types=["linear_attention"], output_gate_type="sigmoid",
        linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128, linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    scan = gdn.PairedPrefillScanGraph(optimize=True)
    torch.manual_seed(173)
    hidden = torch.randn(1, 2048, 128, device="cuda", dtype=torch.bfloat16)

    class LayerModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            reference = hf.Qwen4MoeTextGatedDeltaNet(config, 0).to(device="cuda", dtype=torch.bfloat16)
            self.layer = SingleTokenGatedDeltaNet(
                reference, fused_prefill=True, prefill_scan_mode="paired-updates-graph", prefill_scan_graph=scan,
            )

        def forward(self, input_ids: torch.Tensor, cache: Any, **kwargs: Any) -> SimpleNamespace:
            if cache is None:
                cache = DynamicCache(config=config)
            x = hidden[:, :input_ids.shape[1]]
            # Like PLE, call the same function outside the GDN cache wrapper.
            hf.causal_conv1d_fn(x.transpose(1, 2), x.new_ones((128, 4)), activation="silu")
            return SimpleNamespace(logits=self.layer(x, cache=cache), cache=cache)

    model = LayerModel().eval()
    report = profile_gdn_prefill(SimpleNamespace(model=model, qsa_decode=None), [123] * (2048 + 65))
    assert model.layer.prefill_scan_graph is scan
    for name in ("control", "candidate"):
        counts = report[name]["counts"]
        assert counts["conv_activation"] == counts["conv_with_cache"] == counts["gdn"] == 2
        assert counts["scan_replay"] == counts["eager_scan"] == 1
        assert len(report[f"{name}_probe"]["replay_ms"]) == 10
    assert report["candidate"]["counts"]["direct_prepare_scan_output"] == 1
