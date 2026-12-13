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


@triton.jit
def _combine_prefill(Values, Scores, Rows, Output, WIDTH: tl.constexpr, TILE: tl.constexpr):
    # Rows [token][8 positions in expert order] -> Values [route][channel].
    # Grid [channel tile][token]. Each CTA owns its output, with no atomic adds.
    token = tl.program_id(1)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    total = tl.full((TILE,), 0.0, tl.float32)
    for route in tl.static_range(8):
        pos = tl.load(Rows + token * 8 + route)
        value = tl.load(Values + pos * WIDTH + col).to(tl.float32)
        weight = tl.load(Scores + pos).to(tl.float32)
        # Match the BF16 multiply and each successive index_add_ rounding.
        weighted = (value * weight).to(tl.bfloat16).to(tl.float32)
        total = (total + weighted).to(tl.bfloat16).to(tl.float32)
    tl.store(Output + token * WIDTH + col, total)


def _paired_experts(
    ordered: torch.Tensor, positions: torch.Tensor, scores: torch.Tensor,
    slab: torch.Tensor, experts: torch.Tensor, counts: list[int], layer_base: int, intermediate: int,
) -> torch.Tensor:
    """Consume two unpacked experts at a time and recycle the private input rows."""
    width = ordered.shape[1]
    # Invert the stable sort. Smaller positions in the ordered buffer correspond
    # to lower expert IDs, irrespective of the router's original score order.
    inverse = torch.empty_like(positions)
    inverse.scatter_(0, positions, torch.arange(positions.numel(), device=positions.device))
    rows = inverse.view(-1, 8).sort(dim=1).values
    capacity = max(sum(counts[i:i + 2]) for i in range(0, len(counts), 2))
    scratch = ordered.new_empty((capacity, 2 * intermediate))
    offset = 0
    for first in range(0, len(counts), 2):
        batch = unpack_experts(slab, experts[first:first + 2], layer_base)
        gate_up = batch[:, :2 * intermediate * width].unflatten(1, (2 * intermediate, width))
        down = batch[:, 2 * intermediate * width:].unflatten(1, (width, intermediate))
        # Keep each original GEMM shape. Padding a pair to a common length can
        # select a different rocBLAS reduction, even for the same valid rows.
        start = offset
        pair = counts[first:first + 2]
        for local, count in enumerate(pair):
            stop = offset + count
            torch.mm(ordered[offset:stop], gate_up[local].T, out=scratch[offset - start:stop - start])
            offset = stop
        gate, up = scratch[:offset - start].chunk(2, dim=-1)
        activated = F.silu(gate) * up
        # Both gate/up products have consumed these rows. Later pairs use
        # disjoint ranges, so the down projections can overwrite the inputs.
        offset = start
        for local, count in enumerate(pair):
            stop = offset + count
            torch.mm(activated[offset - start:stop - start], down[local].T, out=ordered[offset:stop])
            offset = stop
    output = ordered.new_empty((rows.shape[0], width))
    _combine_prefill[(width // 256, rows.shape[0])](
        ordered, scores, rows, output, width, 256, num_warps=4, enable_fp_fusion=False,
    )
    return output


def packed_expert_prefill(
    hidden: torch.Tensor, topk: torch.Tensor, scores: torch.Tensor,
    slab: torch.Tensor, layer_base: int, intermediate: int, *, pair_experts: bool = False,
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
    if (pair_experts and 1 < hidden.shape[0] <= 2048 and routes == 8 and width % 256 == 0
            and hidden.dtype == scores.dtype == torch.bfloat16 and not hidden.requires_grad and not scores.requires_grad):
        return _paired_experts(
            ordered_hidden, positions, ordered_scores, slab, experts, host_counts, layer_base, intermediate,
        )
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
