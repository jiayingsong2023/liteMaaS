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


# On gfx1151 the pinned rocBLAS gate/up reduction can change at 384 rows.
# Keep its original GEMM shape for those experts.
_GROUPED_LIMIT = 383


@triton.jit(do_not_specialize=["layer_base"])
def _grouped_projection(
    X, Packed, Factors, Words, Experts, Ends, Order, Compact, Output, layer_base,
    K: tl.constexpr, N: tl.constexpr, DOWN: tl.constexpr,
    ROWS: tl.constexpr, COLS: tl.constexpr, STEP: tl.constexpr,
):
    # Grid [output tile][expert in this bucket][route tile].
    # Slab [expert][8192 gate/up blocks | 4096 down blocks], 144 bytes per block.
    #             [d, dmin | 3 metadata words | 4 x 32 low/high code pairs]
    # Gate/up [expert-ID rows] -> [compact rows] -> SiLU -> down [expert-ID rows].
    expert = tl.program_id(1)
    index = tl.load(Order + expert)
    end = tl.load(Ends + index).to(tl.int32)
    start = tl.load(Ends + index - 1, index > 0, 0).to(tl.int32)
    first = tl.program_id(2) * ROWS
    if first >= end - start:
        return
    row = first + tl.arange(0, ROWS)
    ordered = start + row
    compact = tl.load(Compact + expert).to(tl.int32) + row
    col = tl.program_id(0) * COLS + tl.arange(0, COLS)
    slot = tl.load(Experts + index).to(tl.int64) + layer_base
    block = slot * 12288 + col * (K // 256)
    if DOWN:
        block += 8192
        src, dst = compact, ordered
    else:
        src, dst = ordered, compact
    acc = tl.full((ROWS, COLS), 0.0, tl.float32)
    for offset in tl.range(0, K, STEP, loop_unroll_factor=1):
        k = tl.arange(0, STEP)
        x = tl.load(X + src[:, None] * K + offset + k[None, :], ordered[:, None] < end, 0)
        pos = block + offset // 256
        d = tl.load(Factors + pos * 72).to(tl.float32)
        dmin = tl.load(Factors + pos * 72 + 1).to(tl.float32)
        scales = tl.load(Words + pos * 36 + 1).to(tl.uint32)
        minima = tl.load(Words + pos * 36 + 2).to(tl.uint32)
        extra = tl.load(Words + pos * 36 + 3).to(tl.uint32)
        group = ((k + offset) % 256) // 32
        shift = (group % 4) * 8
        s = (scales[:, None] >> shift[None, :]) & 255
        m = (minima[:, None] >> shift[None, :]) & 255
        z = (extra[:, None] >> shift[None, :]) & 255
        scale = tl.where(group[None, :] < 4, s & 63, ((s >> 6) << 4) | (z & 15))
        minimum = tl.where(group[None, :] < 4, m & 63, ((m >> 6) << 4) | (z >> 4))
        raw = tl.load(Packed + pos[:, None] * 144 + 16 + group[None, :] // 2 * 32 + k[None, :] % 32)
        code = (raw.to(tl.int32) >> (group[None, :] % 2 * 4)) & 15
        # Round at the same boundary as the dense BF16 reference, then accumulate in K order.
        weight = ((d[:, None] * scale) * code - dmin[:, None] * minimum).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(weight), acc)
    tl.store(Output + dst[:, None] * N + col[None, :], acc, ordered[:, None] < end)


def _project_group(
    x: torch.Tensor, output: torch.Tensor, slab: torch.Tensor, experts: torch.Tensor, ends: torch.Tensor,
    order: torch.Tensor, compact: torch.Tensor, layer_base: int, limit: int, *, down: bool, low_registers: bool = False,
) -> None:
    rows = 32 if low_registers or limit <= 32 else 64
    step = 32 if low_registers else 64
    warps = 2 if rows == 32 and not low_registers else 4
    grid = (output.shape[1] // rows, order.numel(), triton.cdiv(limit, rows))
    _grouped_projection[grid](
        x, slab, slab.view(torch.float16), slab.view(torch.int32), experts, ends, order, compact, output,
        layer_base, x.shape[1], output.shape[1], down, rows, rows, step,
        num_warps=warps, num_stages=1, enable_fp_fusion=False,
    )


def _project_small_experts(
    ordered: torch.Tensor, slab: torch.Tensor, experts: torch.Tensor, counts: torch.Tensor,
    sizes: list[int], layer_base: int,
) -> torch.Tensor:
    """Run compact projections in two size buckets. Return the remaining experts in ID order."""
    small = sum(n <= _GROUPED_LIMIT for n in sizes)
    if not small:
        return experts
    tiny = sum(n <= 32 for n in sizes)
    buckets = (counts > 32).int() + (counts > _GROUPED_LIMIT).int()
    order = buckets.argsort(stable=True)
    ends = counts.cumsum(0)
    selected = counts.index_select(0, order[:small])
    offsets = selected.cumsum(0) - selected
    gate_up = ordered.new_empty((sum(n for n in sizes if n <= _GROUPED_LIMIT), 1024))
    groups = [(order[a:b], offsets[a:b], limit)
              for a, b, limit in ((0, tiny, 32), (tiny, small, _GROUPED_LIMIT)) if a < b]
    for ids, compact, limit in groups:
        _project_group(ordered, gate_up, slab, experts, ends, ids, compact, layer_base, limit, down=False)
    gate, up = gate_up.chunk(2, dim=-1)
    activated = F.silu(gate) * up
    # All input reads are complete. Each down tile owns disjoint rows and columns.
    for ids, compact, limit in groups:
        _project_group(activated, ordered, slab, experts, ends, ids, compact, layer_base, limit, down=True)
    return experts.index_select(0, order[small:])


def _paired_experts(
    ordered: torch.Tensor, positions: torch.Tensor, scores: torch.Tensor,
    slab: torch.Tensor, experts: torch.Tensor, counts: list[int], layer_base: int, intermediate: int,
    grouped_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Consume two unpacked experts at a time and recycle the private input rows."""
    width = ordered.shape[1]
    # Invert the stable sort. Smaller positions in the ordered buffer correspond
    # to lower expert IDs, irrespective of the router's original score order.
    inverse = torch.empty_like(positions)
    inverse.scatter_(0, positions, torch.arange(positions.numel(), device=positions.device))
    rows = inverse.view(-1, 8).sort(dim=1).values
    regions = []
    offset = 0
    for count in counts:
        if grouped_counts is None or count > _GROUPED_LIMIT:
            regions.append((offset, count))
        offset += count
    if grouped_counts is not None:
        experts = _project_small_experts(ordered, slab, experts, grouped_counts, counts, layer_base)
    if regions:
        capacity = max(sum(n for _, n in regions[i:i + 2]) for i in range(0, len(regions), 2))
        scratch = ordered.new_empty((capacity, 2 * intermediate))
    for first in range(0, len(regions), 2):
        batch = unpack_experts(slab, experts[first:first + 2], layer_base)
        gate_up = batch[:, :2 * intermediate * width].unflatten(1, (2 * intermediate, width))
        down = batch[:, 2 * intermediate * width:].unflatten(1, (width, intermediate))
        # Keep each original rocBLAS shape even when neighboring experts used the grouped kernel.
        pair = regions[first:first + 2]
        offset = 0
        for local, (start, count) in enumerate(pair):
            stop = offset + count
            torch.mm(ordered[start:start + count], gate_up[local].T, out=scratch[offset:stop])
            offset = stop
        gate, up = scratch[:offset].chunk(2, dim=-1)
        activated = F.silu(gate) * up
        offset = 0
        for local, (start, count) in enumerate(pair):
            stop = offset + count
            torch.mm(activated[offset:stop], down[local].T, out=ordered[start:start + count])
            offset = stop
    output = ordered.new_empty((rows.shape[0], width))
    _combine_prefill[(width // 256, rows.shape[0])](
        ordered, scores, rows, output, width, 256, num_warps=4, enable_fp_fusion=False,
    )
    return output


def packed_expert_prefill(
    hidden: torch.Tensor, topk: torch.Tensor, scores: torch.Tensor,
    slab: torch.Tensor, layer_base: int, intermediate: int, *, pair_experts: bool = False,
    grouped: bool = False,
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
        direct = (grouped and width == 2048 and intermediate == 512 and slab.dtype == torch.uint8
                  and slab.ndim == 2 and slab.shape[1] == 12288 * 144 and slab.is_contiguous()
                  and slab.storage_offset() % 4 == 0)
        return _paired_experts(
            ordered_hidden, positions, ordered_scores, slab, experts, host_counts, layer_base, intermediate,
            counts if direct else None,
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
