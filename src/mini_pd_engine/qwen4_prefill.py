"""Multi-token execution from the GPU-resident Q4_K expert slab."""

import torch
from torch.nn import functional as F
import triton
from triton import language as tl


@triton.jit
def _unpack_expert_batch(
    Packed, Factors, Experts, Dense,
    LAYER_BASE: tl.constexpr, BLOCKS: tl.constexpr, BLOCK_TILE: tl.constexpr,
):
    # Slab [expert][block][two f16 factors | twelve metadata bytes | 128 code bytes].
    # CTA [BLOCK_TILE blocks of one selected expert][256 output channels].
    expert = tl.program_id(1)
    slot = (LAYER_BASE + tl.load(Experts + expert)).to(tl.int64)
    local_block = tl.program_id(0) * BLOCK_TILE + tl.arange(0, BLOCK_TILE)
    col = tl.arange(0, 256)
    group = col // 32
    byte = (slot * BLOCKS + local_block[:, None]) * 144
    active = local_block[:, None] < BLOCKS
    d = tl.load(Factors + byte // 2, active, 0).to(tl.float32)
    dmin = tl.load(Factors + byte // 2 + 1, active, 0).to(tl.float32)
    scale_byte = tl.load(Packed + byte + 4 + group[None, :] % 4, active, 0).to(tl.int32)
    min_byte = tl.load(Packed + byte + 8 + group[None, :] % 4, active, 0).to(tl.int32)
    extra = tl.load(Packed + byte + 12 + group[None, :] % 4, active, 0).to(tl.int32)
    scale = tl.where(group < 4, scale_byte & 63, ((scale_byte >> 6) << 4) | (extra & 15))
    minimum = tl.where(group < 4, min_byte & 63, ((min_byte >> 6) << 4) | (extra >> 4))
    packed = tl.load(Packed + byte + 16 + group[None, :] // 2 * 32 + col[None, :] % 32, active, 0)
    code = (packed.to(tl.int32) >> (4 * (group % 2))) & 15
    weight = (d * scale) * code - dmin * minimum
    index = (expert * BLOCKS + local_block[:, None]) * 256 + col[None, :]
    tl.store(Dense + index, weight, active)


def unpack_experts(slab: torch.Tensor, experts: torch.Tensor, layer_base: int) -> torch.Tensor:
    blocks = slab.shape[1] // 144
    dense = torch.empty((experts.numel(), blocks * 256), dtype=torch.bfloat16, device=slab.device)
    _unpack_expert_batch[(triton.cdiv(blocks, 4), experts.numel())](
        slab, slab.view(torch.float16), experts, dense, layer_base, blocks, 4,
        num_warps=4, enable_fp_fusion=False,
    )
    return dense


def packed_expert_prefill(
    hidden: torch.Tensor, topk: torch.Tensor, scores: torch.Tensor,
    slab: torch.Tensor, layer_base: int, intermediate: int,
) -> torch.Tensor:
    """Group routes once and preserve each token's expert-ID accumulation order."""
    width = hidden.shape[1]
    routes = topk.shape[1]
    sorted_ids, positions = topk.flatten().sort(stable=True)
    experts, counts = sorted_ids.unique_consecutive(return_counts=True)
    host_counts = counts.tolist()
    token_rows = positions // routes
    ordered_hidden = hidden.index_select(0, token_rows)
    ordered_scores = scores.flatten().index_select(0, positions)
    output = torch.zeros_like(hidden)
    offset = 0
    for first in range(0, len(host_counts), 8):
        batch = unpack_experts(slab, experts[first:first + 8], layer_base)
        gate_up = batch[:, :2 * intermediate * width].unflatten(1, (2 * intermediate, width))
        down = batch[:, 2 * intermediate * width:].unflatten(1, (width, intermediate))
        for local, count in enumerate(host_counts[first:first + 8]):
            stop = offset + count
            gate, up = F.linear(ordered_hidden[offset:stop], gate_up[local]).chunk(2, dim=-1)
            value = F.linear(F.silu(gate) * up, down[local]) * ordered_scores[offset:stop, None]
            output.index_add_(0, token_rows[offset:stop], value.to(output.dtype))
            offset = stop
    return output
