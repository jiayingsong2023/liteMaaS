"""RDNA integer projection of resident GGML Q4_K experts and Q8 activations."""

import torch
import triton
from triton import language as tl


@triton.jit
def _quantize32(
    X, Codes, Scales, Sums, K: tl.constexpr, WITH_SUMS: tl.constexpr = True, SWIGLU: tl.constexpr = False,
):
    # X [expert or shared input][K]. One wave produces a 32-value group.
    # Codes store eight words with four signed bytes each.
    expert = tl.program_id(0)
    group = tl.program_id(1)
    lane = tl.arange(0, 32)
    index = group * 32 + lane
    if SWIGLU:
        # X [expert][gate K | up K]. Keep both BF16 roundings before quantization.
        gate = tl.load(X + expert * 2 * K + index).to(tl.float32)
        up = tl.load(X + expert * 2 * K + K + index).to(tl.float32)
        silu = (gate * tl.sigmoid(gate)).to(X.dtype.element_ty).to(tl.float32)
        values = (silu * up).to(X.dtype.element_ty).to(tl.float32)
    else:
        values = tl.load(X + expert * K + index).to(tl.float32)
    maximum = tl.max(tl.abs(values), 0)
    scale = maximum / 127.0
    ratio = tl.div_rn(tl.abs(values) * 127.0, tl.where(maximum > 0, maximum, 1.0))
    magnitude = tl.floor(ratio + 0.5).to(tl.int32)
    quant = tl.where(values < 0, -magnitude, magnitude)
    quant = tl.maximum(-127, tl.minimum(127, quant))
    words = tl.sum(tl.reshape((quant.to(tl.uint32) & 255) << ((lane % 4) * 8), (8, 4)), axis=1)
    offset = expert * (K // 32) + group
    tl.store(Codes + offset * 8 + tl.arange(0, 8), words)
    tl.store(Scales + offset, scale)
    if WITH_SUMS:
        tl.store(Sums + offset, tl.sum(quant, 0) * scale)


@triton.jit
def _integer_matvec(
    Factors, Words, Metadata, Routing, Codes, Scales, Sums, Output,
    SLOT_BYTES: tl.constexpr, OFFSET: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
    ROWS: tl.constexpr, PAIRS: tl.constexpr, ROUTES_PER_ROW: tl.constexpr, FULL_ROWS: tl.constexpr = False,
):
    # Expert slot [N][Q4_K block]. A block contains four low/high nibble pairs.
    # CTA [row tile][paired groups][8 words]; each weight word serves both dots.
    expert = tl.program_id(1)
    slot = tl.load(Routing + expert).to(tl.int64)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    pair = tl.arange(0, PAIRS)
    word = tl.arange(0, 8)
    base = slot * SLOT_BYTES + OFFSET + row[:, None] * (K // 256 * 144)
    valid = row[:, None] < N
    row_mask = None if FULL_ROWS else valid
    fill = None if FULL_ROWS else 0
    # Gate/up: [request][sorted route] -> [request]. Down: one input per route.
    x_base = (expert // ROUTES_PER_ROW) * (K // 32)
    acc = tl.full((ROWS, PAIRS), 0.0, tl.float32)
    for start in range(0, K // 64, PAIRS):
        p = start + pair
        block = base + p[None, :] // 4 * 144
        bytepair = p % 2
        full = p % 4 < 2
        # The first four groups use the low six metadata bits. The last four
        # combine the first metadata words' high bits with extra nibbles.
        s = tl.load(Metadata + block // 2 + 2 + bytepair, row_mask, fill).to(tl.int32)
        m = tl.load(Metadata + block // 2 + 4 + bytepair, row_mask, fill).to(tl.int32)
        e = tl.load(Metadata + block // 2 + 6 + bytepair, row_mask, fill).to(tl.int32)
        scale_lo = tl.where(full, s & 63, ((s & 0x00c0) >> 2) | (e & 15))
        scale_hi = tl.where(full, (s >> 8) & 63, ((s & 0xc000) >> 10) | ((e >> 8) & 15))
        min_lo = tl.where(full, m & 63, ((m & 0x00c0) >> 2) | ((e >> 4) & 15))
        min_hi = tl.where(full, (m >> 8) & 63, ((m & 0xc000) >> 10) | ((e >> 12) & 15))
        offset = (block // 4 + 4 + (p % 4) * 8)[:, :, None] + word[None, None, :]
        packed = tl.load(Words + offset, None if FULL_ROWS else valid[:, :, None], fill)
        xl = tl.load(Codes + (x_base + 2 * p[:, None]) * 8 + word[None, :])
        xh = tl.load(Codes + (x_base + 2 * p[:, None] + 1) * 8 + word[None, :])
        dl = tl.inline_asm_elementwise(
            "v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[0,1,0]", "=v,v,v",
            [packed & 0x0f0f0f0f, xl[None, :, :]], dtype=tl.int32, is_pure=True, pack=1,
        )
        dh = tl.inline_asm_elementwise(
            "v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[0,1,0]", "=v,v,v",
            [(packed >> 4) & 0x0f0f0f0f, xh[None, :, :]], dtype=tl.int32, is_pure=True, pack=1,
        )
        d = tl.load(Factors + block // 2, row_mask, fill).to(tl.float32)
        dmin = tl.load(Factors + block // 2 + 1, row_mask, fill).to(tl.float32)
        scale_term_lo = tl.sum(dl, axis=2) * scale_lo * tl.load(Scales + x_base + 2 * p)[None, :]
        scale_term_hi = tl.sum(dh, axis=2) * scale_hi * tl.load(Scales + x_base + 2 * p + 1)[None, :]
        minimum_term_lo = min_lo * tl.load(Sums + x_base + 2 * p)[None, :]
        minimum_term_hi = min_hi * tl.load(Sums + x_base + 2 * p + 1)[None, :]
        acc += d * (scale_term_lo + scale_term_hi) - dmin * (minimum_term_lo + minimum_term_hi)
    tl.store(Output + expert * N + row, tl.sum(acc, 1), None if FULL_ROWS else row < N)


def integer_projection(
    hidden: torch.Tensor, slab: torch.Tensor, routing: torch.Tensor, output: torch.Tensor,
    *, offset: int = 0, shared: bool = True, fused_swiglu: bool = False, tune_rows: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the activation codes and scales so a Q8 expert can reuse them."""
    experts = hidden.numel() // hidden.shape[-1]
    width = hidden.shape[-1] // 2 if fused_swiglu else hidden.shape[-1]
    routes, rows = output.shape
    if experts < 1 or routes < 1 or routes % experts or (not shared and experts != routes):
        raise ValueError("expected complete route groups for every input row")
    codes = torch.empty((experts, width // 4), dtype=torch.uint32, device=hidden.device)
    scales = torch.empty((experts, width // 32), dtype=torch.float32, device=hidden.device)
    sums = torch.empty_like(scales)
    _quantize32[(experts, width // 32)](hidden, codes, scales, sums, width, SWIGLU=fused_swiglu, num_warps=1)
    pairs = 16 if width == 2048 else 8 if width % 512 == 0 else 4
    gate_up = shared and width == 2048 and rows == 1024
    down = fused_swiglu and width == 512 and rows == 2048
    tile_rows = 8 if tune_rows and down else 4
    full_rows = tune_rows and (gate_up or down) and rows % tile_rows == 0
    _integer_matvec[(triton.cdiv(rows, tile_rows), routes)](
        slab.view(torch.float16), slab.view(torch.uint32), slab.view(torch.uint16),
        routing, codes, scales, sums, output, slab.shape[1], offset, width, rows, tile_rows, pairs, routes // experts,
        FULL_ROWS=full_rows, num_warps=4,
    )
    return codes, scales


@triton.jit
def _q8_matvec(Weights, Factors, Codes, Scales, Output, K: tl.constexpr, N: tl.constexpr,
               ROWS: tl.constexpr, TILE: tl.constexpr, TOKENS: tl.constexpr = 1):
    # Weights [output row][K/4 words], Factors [output row][K/32 scales].
    # CTA tiles ROWS outputs and TILE words across K.
    # Grid [row tile][token]. Adjacent programs share weight rows via cache.
    token = tl.program_id(0) % TOKENS
    Codes += token * (K // 4)
    Scales += token * (K // 32)
    Output += token * N
    row = (tl.program_id(0) // TOKENS) * ROWS + tl.arange(0, ROWS)
    word = tl.arange(0, TILE)
    acc = tl.full((ROWS, TILE), 0.0, tl.float32)
    for start in range(0, K // 4, TILE):
        j = start + word
        weight = tl.load(Weights + row[:, None] * (K // 4) + j[None, :], row[:, None] < N, 0)
        factor = tl.load(Factors + row[:, None] * (K // 32) + j[None, :] // 8, row[:, None] < N, 0)
        code = tl.load(Codes + j)
        scale = tl.load(Scales + j // 8)
        dot = tl.inline_asm_elementwise(
            "v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,1,0]", "=v,v,v",
            [weight, code[None, :]], dtype=tl.int32, is_pure=True, pack=1,
        )
        acc += dot * factor.to(tl.float32) * scale[None, :]
    tl.store(Output + row, tl.sum(acc, 1), row < N)


@triton.jit
def _q8_wave_row(
    Weights, Factors, Codes, Scales, Output, row, K: tl.constexpr, CACHE: tl.constexpr,
):
    # gfx1151: one 32-lane wave per output row, two signed dot4 words per lane.
    # W [row][K/256 tiles][64 words]   F [row][K/256 tiles][8 scales]
    # X      [K/256 tiles][64 words]   S      [K/256 tiles][8 scales]
    word = tl.arange(0, 64)
    acc = tl.full((64,), 0.0, tl.float32)
    for start in range(0, K // 4, 64):
        j = start + word
        weight = tl.load(Weights + row * (K // 4) + j, cache_modifier=CACHE)
        code = tl.load(Codes + j)
        factor = tl.load(Factors + row * (K // 32) + j // 8).to(tl.float32)
        scale = tl.load(Scales + j // 8)
        dot = tl.inline_asm_elementwise(
            "v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,1,0]", "=v,v,v",
            [weight, code], dtype=tl.int32, is_pure=True, pack=1,
        )
        acc = tl.fma(dot.to(tl.float32) * factor, scale, acc)
    # Match the 4x64 kernel's FP32 tree (XOR 32,4,2,1,16,8). Fold the
    # halves first, then map the wave's XOR 8,4,2,1,16 to 4,2,1,16,8.
    pairs = tl.sum(tl.reshape(acc, (2, 32)), 0)
    lane = tl.arange(0, 32)
    permuted = tl.gather(pairs, ((lane >> 1) & 7) + (lane & 1) * 16 + (lane >> 4) * 8, axis=0)
    tl.store(Output + row, tl.sum(permuted, 0))


@triton.jit
def _q8_wave_matvec(Weights, Factors, Codes, Scales, Output, K: tl.constexpr, CACHE: tl.constexpr):
    _q8_wave_row(Weights, Factors, Codes, Scales, Output, tl.program_id(0), K, CACHE)


@triton.jit
def _q8_half_row(Weights, Factors, Codes, Scales, START: tl.constexpr, CACHE: tl.constexpr):
    # One wave handles two 32-group strips in a 4096-wide Q8 row.
    # [ 0..31 | 32..63 | 64..95 | 96..127 ] x 8 packed dot4 words
    #   first             first
    #           second             second
    group = tl.arange(0, 32)
    acc = tl.full((32,), 0.0, tl.float32)
    for start in tl.static_range(0, 128, 64):
        j = START + start + group
        word = j[:, None] * 8 + tl.arange(0, 8)[None, :]
        weight = tl.load(Weights + word, cache_modifier=CACHE)
        code = tl.load(Codes + word)
        dot = tl.inline_asm_elementwise(
            "v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,1,0]", "=v,v,v",
            [weight, code], dtype=tl.int32, is_pure=True, pack=1,
        )
        acc += tl.sum(dot, axis=1).to(tl.float32) * tl.load(Factors + j).to(tl.float32) * tl.load(Scales + j)
    return tl.sum(acc, axis=0)


@triton.jit
def _q8_wave_out(Weights, Factors, Codes, Scales, Output, CACHE: tl.constexpr):
    # Grid [output row], one 32-lane CTA. Preserve the grouped kernel's
    # final XOR-32 addition *after* the two 32-group FP32 reductions.
    row = tl.program_id(0)
    Weights += row * 1024
    Factors += row * 128
    left = _q8_half_row(Weights, Factors, Codes, Scales, 0, CACHE)
    right = _q8_half_row(Weights, Factors, Codes, Scales, 32, CACHE)
    tl.store(Output + row, left + right)


@triton.jit
def _q8_grouped_matvec(
    Weights, Factors, Codes, Scales, Output, K: tl.constexpr, N: tl.constexpr, WEIGHT_CACHE: tl.constexpr = "",
    TOKENS: tl.constexpr = 1,
):
    # CTA [2 outputs][64 quant groups][8 dot4 words per group].
    # Scale each complete 32-value integer dot product once after reduction.
    # Grid [row tile][token]. Adjacent programs share weight rows via cache.
    token = tl.program_id(0) % TOKENS
    Codes += token * (K // 4)
    Scales += token * (K // 32)
    Output += token * N
    row = (tl.program_id(0) // TOKENS) * 2 + tl.arange(0, 2)
    group = tl.arange(0, 64)
    lanes = tl.arange(0, 8)
    acc = tl.full((2, 64), 0.0, tl.float32)
    for start in range(0, K // 32, 64):
        j = start + group
        word = j[:, None] * 8 + lanes[None, :]
        weight = tl.load(
            Weights + row[:, None, None] * (K // 4) + word[None, :, :], row[:, None, None] < N, 0,
            cache_modifier=WEIGHT_CACHE,
        )
        code = tl.load(Codes + word)
        factor = tl.load(Factors + row[:, None] * (K // 32) + j[None, :], row[:, None] < N, 0).to(tl.float32)
        scale = tl.load(Scales + j)
        dot = tl.inline_asm_elementwise(
            "v_dot4_i32_iu8 $0, $1, $2, 0 neg_lo:[1,1,0]", "=v,v,v",
            [weight, code[None, :, :]], dtype=tl.int32, is_pure=True, pack=1,
        )
        acc += tl.sum(dot, axis=2).to(tl.float32) * factor * scale[None, :]
    tl.store(Output + row, tl.sum(acc, axis=1), row < N)


def quantize_q8_projection_input(hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    width = hidden.shape[-1]
    tokens = hidden.numel() // width
    codes = torch.empty(tokens * width // 4, dtype=torch.uint32, device=hidden.device)
    scales = torch.empty(tokens * width // 32, dtype=torch.float32, device=hidden.device)
    if tokens:
        _quantize32[(tokens, width // 32)](hidden, codes, scales, None, width, WITH_SUMS=False, num_warps=1)
    return codes, scales


def integer_q8_projection_from_codes(
    codes: torch.Tensor, scales: torch.Tensor, weights: torch.Tensor, factors: torch.Tensor, output: torch.Tensor,
    *, group_weight_cache: str = "", wave: bool = False,
) -> None:
    rows, width = weights.shape
    tokens = output.numel() // rows
    if not tokens:
        return
    packed = weights.view(torch.uint32)
    if wave and tokens == 1 and (rows, width) == (2048, 4096):
        _q8_wave_out[(rows,)](packed, factors, codes, scales, output, group_weight_cache, num_warps=1)
    elif (width == 2048 and rows >= 8192) or (width == 4096 and rows == 2048):
        _q8_grouped_matvec[(tokens * triton.cdiv(rows, 2),)](
            packed, factors, codes, scales, output, width, rows, group_weight_cache, TOKENS=tokens, num_warps=4,
        )
    elif wave and tokens == 1 and width in (256, 512, 2048, 8192):
        hint = ".cg" if width in (256, 8192) or (width == 2048 and rows >= 1024) else ""
        _q8_wave_matvec[(rows,)](packed, factors, codes, scales, output, width, hint, num_warps=1)
    else:
        _q8_matvec[(tokens * triton.cdiv(rows, 4),)](
            packed, factors, codes, scales, output, width, rows, 4, min(64, width // 4), TOKENS=tokens, num_warps=4,
        )


def integer_q8_projection(
    hidden: torch.Tensor, weights: torch.Tensor, factors: torch.Tensor, output: torch.Tensor,
    *, group_weight_cache: str = "", wave: bool = False,
) -> None:
    if hidden.numel() == 0:
        return
    codes, scales = quantize_q8_projection_input(hidden)
    integer_q8_projection_from_codes(
        codes, scales, weights, factors, output, group_weight_cache=group_weight_cache, wave=wave,
    )
