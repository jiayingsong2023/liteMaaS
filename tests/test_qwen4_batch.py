"""Batched work must preserve the scalar reduction order and per-request indices."""

import pytest
import torch

from mini_pd_engine.qwen4_qsa import indexed_attention


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU")
@pytest.mark.parametrize("selection", [1, 2051])
@pytest.mark.parametrize("width", [2, 3, 4, 7, 8])
def test_heterogeneous_attention(selection: int, width: int) -> None:
    rng = torch.Generator(device="cuda").manual_seed(702)
    arena = torch.randn((2, 1, 2, 128, 256), generator=rng, device="cuda", dtype=torch.bfloat16)
    q = torch.randn((width, 16, 1, 256), generator=rng, device="cuda", dtype=torch.bfloat16)
    table = torch.tensor([[6, 0, -1, -1], [3, 1, 5, 2]]*4, device="cuda", dtype=torch.int32)[:width]
    lengths = (17, 53, 30, 60, 20, 50, 31, 64)[:width]
    positions = torch.tensor(lengths, device="cuda")-1
    ids = torch.arange(selection, device="cuda", dtype=torch.int32).repeat(width, 1)
    actual = indexed_attention(q, *arena, ids, 0.0625, position=positions, page_table=table, logical_length=64)
    for i, length in enumerate(lengths):
        expected = indexed_attention(q[i:i+1], *arena, ids[i], 0.0625, position=positions[i:i+1],
                                     page_table=table[i], logical_length=64)
        assert torch.equal(actual[i:i+1].view(torch.int16), expected.view(torch.int16))
        idx = torch.arange(min(length, selection), device="cuda")
        kv = arena.index_select(3, table[i, idx // 16] * 16 + idx % 16)
        ref = torch.nn.functional.scaled_dot_product_attention(q[i:i+1], *(t.repeat_interleave(8, 1) for t in kv))
        torch.testing.assert_close(actual[i:i+1].transpose(1, 2), ref, atol=0.016, rtol=0.02)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="ROCm")
def test_joint_expert_routes() -> None:
    from mini_pd_engine.gguf_quant import decode_blocks
    from mini_pd_engine.qwen4_int8 import integer_projection

    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151"):
        pytest.skip("gfx1151 integer dot")
    rng = torch.Generator(device="cuda").manual_seed(159)
    x = torch.randn((2, 512), device="cuda", dtype=torch.bfloat16, generator=rng)
    blocks = torch.randint(256, (4, 12, 2, 144), dtype=torch.uint8, device="cuda", generator=rng)
    blocks[..., :4] = torch.tensor([0, 35, 0, 32], dtype=torch.uint8, device="cuda")
    rows = x.float().view(2, -1, 32)
    maximum = rows.abs().amax(-1, keepdim=True)
    quant = ((rows.abs() * 127 / maximum + 0.5).floor() * rows.sign() * (maximum / 127)).flatten(1)
    for ids in ((0, 2, 0, 2), (0, 2, 1, 3)):
        routing = torch.tensor(ids, device="cuda", dtype=torch.int32)
        result = torch.empty((4, 12), device="cuda")
        integer_projection(x, blocks.flatten(1), routing, result)
        expected = torch.stack([decode_blocks(blocks[i], 12).view(12, 512) @ quant[j // 2]
                                for j, i in enumerate(ids)])
        torch.testing.assert_close(result, expected, atol=0.0002, rtol=0.00004)
        control = torch.empty_like(result)
        for i in range(2):
            integer_projection(x[i:i+1], blocks.flatten(1), routing[i*2:i*2+2], control[i*2:i*2+2])
        assert torch.equal(result.view(torch.int32), control.view(torch.int32))


def test_reject_invalid_groups_and_graph_shape() -> None:
    from mini_pd_engine.qwen4_batch import BatchedDecode, routed_projections
    from mini_pd_engine.qwen4_int8 import integer_projection

    with pytest.raises(ValueError, match="route groups"):
        integer_projection(torch.empty(2, 512), torch.empty(0), torch.empty(3), torch.empty(3, 12))
    with pytest.raises(ValueError, match="eight resident routes"):
        routed_projections(torch.empty(2, 2048), torch.empty(0), torch.empty(2, 4), False)
    with pytest.raises(ValueError, match="private"):
        BatchedDecode([])
    with pytest.raises(ValueError, match="per-request"):
        indexed_attention(torch.empty(2, 16, 1, 256), *torch.empty(2, 1, 2, 16, 256), None, 1.0)


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="ROCm")
def test_captured_operators(monkeypatch: pytest.MonkeyPatch) -> None:
    from pathlib import Path

    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx1151"):
        pytest.skip("gfx1151")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    from profile_m11 import profile

    stats = profile(1, 1)
    for key in ("same", "disjoint", "gdn_2048_to_12288", "gdn_4096_to_2048", "paged_attention"):
        assert stats[key]["equal_bits"] and len(stats[key]["joint_us"]) == 1
