"""Single-token Q4_K expert projections from a resident packed slab."""

import torch
from torch.nn import functional as F
import triton
from triton import language as tl


@triton.jit
def _matvec(
    Packed, Factors, Routing, X, Y,
    SLOT_BYTES: tl.constexpr, OFFSET: tl.constexpr, K: tl.constexpr,
    N: tl.constexpr, ROWS: tl.constexpr, TILE_K: tl.constexpr, SHARED_X: tl.constexpr,
):
    # Slab: [slot][gate rows | up rows | down rows].
    # Row:  [block 0][block 1] ... [block K/256 - 1].
    # Block: [d:f16 | dmin:f16 | 12 scale/min bytes | 128 nibble bytes].
    # Grid (row tile, expert). Lanes cover the input axis of each output row.
    expert = tl.program_id(1)
    slot = tl.load(Routing + expert).to(tl.int64)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, TILE_K)
    row_start = slot * SLOT_BYTES + OFFSET + row[:, None] * (K // 256 * 144)
    valid = row[:, None] < N
    input_start = 0 if SHARED_X else expert * K
    partial = tl.full((ROWS, TILE_K), 0, tl.float32)
    for start in range(0, K, TILE_K):
        group = (start + col) % 256 // 32
        block = row_start + (start + col[None, :]) // 256 * 144
        d = tl.load(Factors + block // 2, valid, 0).to(tl.float32)
        dmin = tl.load(Factors + block // 2 + 1, valid, 0).to(tl.float32)
        scale_base = tl.load(Packed + block + 4 + group % 4, valid, 0).to(tl.int32)
        min_base = tl.load(Packed + block + 8 + group % 4, valid, 0).to(tl.int32)
        extra = tl.load(Packed + block + 12 + group % 4, valid, 0).to(tl.int32)
        scale = tl.where(group < 4, scale_base & 63, ((scale_base >> 6) << 4) | (extra & 15))
        minimum = tl.where(group < 4, min_base & 63, ((min_base >> 6) << 4) | (extra >> 4))
        q = tl.load(Packed + block + 16 + group // 2 * 32 + col % 32, valid, 0).to(tl.int32)
        code = (q >> (4 * (group % 2))) & 15
        weight = ((d * scale) * code - dmin * minimum).to(X.dtype.element_ty).to(tl.float32)
        x = tl.load(X + input_start + start + col).to(tl.float32)
        partial += weight * x[None, :]
    tl.store(Y + expert * N + row, tl.sum(partial, axis=1), row < N)


@triton.jit
def _combine(Values, Routing, Scores, Output, WIDTH: tl.constexpr, ROUTES: tl.constexpr, TILE: tl.constexpr):
    # Tile over output columns. Expert rows are ordered by expert ID as in the reference.
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    dtype: tl.constexpr = Values.dtype.element_ty
    result = tl.full((TILE,), 0, tl.float32)
    for expert in tl.static_range(ROUTES):
        position = tl.load(Routing + ROUTES + expert)
        score = tl.load(Scores + position).to(tl.float32)
        value = tl.load(Values + expert * WIDTH + col, col < WIDTH, 0).to(tl.float32)
        weighted = (value * score).to(dtype).to(tl.float32)
        result = (result + weighted).to(dtype).to(tl.float32)
    tl.store(Output + col, result, col < WIDTH)


@triton.jit
def _resident_route(Experts, Routing, layer_base, ROUTES: tl.constexpr, TILE: tl.constexpr):
    # Input [top-k score position]; output [sorted slot IDs | original score positions].
    position = tl.arange(0, TILE)
    expert = tl.load(Experts + position, position < ROUTES, 0).to(tl.int32)
    key = tl.where(position < ROUTES, expert * ROUTES + position, 0x7FFFFFFF)
    ordered = tl.sort(key, descending=False)
    tl.store(Routing + position, layer_base + ordered // ROUTES, position < ROUTES)
    tl.store(Routing + ROUTES + position, ordered % ROUTES, position < ROUTES)


def resident_routing(expert_ids: torch.Tensor, layer_base: int) -> torch.Tensor:
    routes = expert_ids.numel()
    result = torch.empty((2, routes), dtype=torch.int32, device=expert_ids.device)
    _resident_route[(1,)](expert_ids, result, layer_base, routes, triton.next_power_of_2(routes), num_warps=1)
    return result


def packed_expert_forward(
    hidden: torch.Tensor, slab: torch.Tensor, routing: torch.Tensor, scores: torch.Tensor,
    intermediate: int,
) -> torch.Tensor:
    """Evaluate one token using packed slots and the score positions in routing[1]."""
    width = hidden.shape[-1]
    routes = routing.shape[-1]
    projections = hidden.new_empty((routes, 2 * intermediate))
    values = hidden.new_empty((routes, width))
    factors = slab.view(torch.float16)
    rows = 1
    _matvec[(triton.cdiv(2 * intermediate, rows), routes)](
        slab, factors, routing, hidden, projections, slab.shape[1], 0, width, 2 * intermediate,
        rows, 256, True, num_warps=2, enable_fp_fusion=False,
    )
    gate, up = projections.chunk(2, dim=-1)
    activated = F.silu(gate) * up
    down_offset = 2 * intermediate * (width // 256 * 144)
    _matvec[(triton.cdiv(width, rows), routes)](
        slab, factors, routing, activated, values, slab.shape[1], down_offset, intermediate, width,
        rows, min(intermediate, 512), False, num_warps=2, enable_fp_fusion=False,
    )
    output = torch.empty_like(hidden)
    _combine[(triton.cdiv(width, 256),)](values, routing, scores, output, width, routes, 256)
    return output
