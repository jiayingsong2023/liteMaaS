"""Single-token Q4_K expert projections from a resident packed slab."""

import torch
from torch.nn import functional as F
import triton
from triton import language as tl
from triton.language.extra import libdevice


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
def _combine(
    Values, Routing, Scores, Output, WIDTH: tl.constexpr, ROUTES: tl.constexpr, TILE: tl.constexpr,
    Shared=None, Gate=None, Residual=None, Inject=None,
):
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
    if Shared is not None:
        # One BF16 shared output row, with one scalar gate for all tiles.
        z = tl.load(Gate).to(tl.float32)
        gate = tl.div_rn(1.0, 1.0 + libdevice.exp(-z)).to(dtype).to(tl.float32)
        weighted = (tl.load(Shared + col, col < WIDTH, 0).to(tl.float32) * gate).to(dtype)
        result += weighted.to(tl.float32)
    if Residual is None:
        tl.store(Output + col, result, col < WIDTH)
    else:
        # [4 residual branches][2048 channels]. Keep the rounded MoE tile
        # in registers across all four injections, preserving both BF16 casts.
        block = result.to(dtype).to(tl.float32)
        for branch in tl.static_range(4):
            offset = branch * WIDTH + col
            residual = tl.load(Residual + offset).to(tl.float32)
            weight = tl.load(Inject + branch).to(tl.float32)
            injection = (block * weight).to(dtype).to(tl.float32)
            tl.store(Output + offset, residual + injection)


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


@triton.jit
def _router_topk(Logits, Scores, Indices, EXPERTS: tl.constexpr, TOP: tl.constexpr, NORMALIZE: tl.constexpr):
    # One CTA loads the whole expert row, then sorts [FP32 probability | expert key].
    expert = tl.arange(0, EXPERTS)
    logits = tl.load(Logits + expert).to(tl.float32)
    exp = tl.exp(logits - tl.max(logits, 0))
    probs = exp / tl.sum(exp, 0)
    bits = probs.to(tl.uint32, bitcast=True).to(tl.uint64)
    # For equal probabilities, select the lowest expert IDs at the cutoff.
    key = (bits << 32) | (EXPERTS - expert).to(tl.uint64)
    ordered = tl.sort(key, descending=True)
    selected = (ordered >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    if NORMALIZE:
        selected /= tl.sum(tl.where(expert < TOP, selected, 0.0), 0)
    index = EXPERTS - (ordered & 0xffffffff).to(tl.int32)
    tl.store(Scores + expert, selected, expert < TOP)
    tl.store(Indices + expert, index, expert < TOP)


def single_token_topk(
    logits: torch.Tensor, top: int, *, normalize: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = logits.new_empty((1, top))
    indices = torch.empty((1, top), dtype=torch.long, device=logits.device)
    _router_topk[(1,)](logits, scores, indices, logits.shape[-1], top, normalize, num_warps=4)
    return scores, indices


def packed_expert_forward(
    hidden: torch.Tensor, slab: torch.Tensor, routing: torch.Tensor, scores: torch.Tensor,
    intermediate: int, *, activation_bits: str = "bf16", tune_rows: bool = False,
) -> torch.Tensor:
    """Evaluate one token using packed slots and the score positions in routing[1]."""
    width = hidden.shape[-1]
    routes = routing.shape[-1]
    projections = hidden.new_empty((routes, 2 * intermediate))
    values = hidden.new_empty((routes, width))
    factors = slab.view(torch.float16)
    rows = 1
    if activation_bits == "bf16":
        _matvec[(triton.cdiv(2 * intermediate, rows), routes)](
            slab, factors, routing, hidden, projections, slab.shape[1], 0, width, 2 * intermediate,
            rows, 256, True, num_warps=2, enable_fp_fusion=False,
        )
    else:
        from .qwen4_int8 import integer_projection

        integer_projection(hidden, slab, routing, projections, tune_rows=tune_rows)
    down_offset = 2 * intermediate * (width // 256 * 144)
    if activation_bits == "all":
        integer_projection(
            projections, slab, routing, values, offset=down_offset, shared=False, fused_swiglu=True,
            tune_rows=tune_rows,
        )
    else:
        gate, up = projections.chunk(2, dim=-1)
        activated = F.silu(gate) * up
        _matvec[(triton.cdiv(width, rows), routes)](
            slab, factors, routing, activated, values, slab.shape[1], down_offset, intermediate, width,
            rows, min(intermediate, 512), False, num_warps=2, enable_fp_fusion=False,
        )
    output = torch.empty_like(hidden)
    _combine[(triton.cdiv(width, 256),)](values, routing, scores, output, width, routes, 256)
    return output
