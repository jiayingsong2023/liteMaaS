"""Fused pointwise stages for Qwen4 Hyper-Connection."""

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
import triton
from triton import language as tl
from triton.language.extra import libdevice


@triton.jit
def _normalize(X, W, Norm, WIDTH: tl.constexpr, BRANCHES: tl.constexpr, EPS: tl.constexpr,
               Block=None, Inject=None, Updated=None):
    # Residual [token][branch][hidden channel]. Each CTA normalizes one branch.
    idx = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    x = tl.load(X + idx).to(tl.float32)
    if Block is not None:
        # [one block row] x [branch scalar] -> [updated branch][channel].
        # Retain the BF16 sum for both the residual and the RMS calculation.
        dtype: tl.constexpr = X.dtype.element_ty
        block = tl.load(Block + tl.arange(0, WIDTH)).to(tl.float32)
        weight = tl.load(Inject + tl.program_id(0)).to(tl.float32)
        update = (block * weight).to(dtype).to(tl.float32)
        x = (x + update).to(dtype).to(tl.float32)
        tl.store(Updated + idx, x)
    w = tl.load(W + idx % (WIDTH * BRANCHES)).to(tl.float32) + 1.0
    rms = tl.sum(x * x, 0) / WIDTH
    tl.store(Norm + idx, (x * tl.rsqrt(rms + EPS)) * w)


@triton.jit
def _gates(Projected, Rank, Inject, WIDTH: tl.constexpr, BRANCHES: tl.constexpr, INJECT: tl.constexpr):
    # Projected [token][rank values | optional residual gates]. One CTA per token.
    token = tl.program_id(0)
    Projected += token * (WIDTH + (BRANCHES if INJECT else 0))
    Rank += token * WIDTH
    Inject += token * BRANCHES
    col = tl.arange(0, WIDTH)
    dtype: tl.constexpr = Projected.dtype.element_ty
    value = (tl.load(Projected + col).to(tl.float32) / BRANCHES).to(dtype).to(tl.float32)
    tl.store(Rank + col, value * tl.sigmoid(value))
    if INJECT:
        branch = tl.arange(0, BRANCHES)
        value = (tl.load(Projected + WIDTH + branch).to(tl.float32) / BRANCHES).to(dtype).to(tl.float32)
        tl.store(Inject + branch, tl.sigmoid(value).to(dtype).to(tl.float32) * 2.0)


@triton.jit
def _mix(Norm, Mix, Output, WIDTH: tl.constexpr, BRANCHES: tl.constexpr, TILE: tl.constexpr):
    # CTA [one token][all branches][a tile of channels]. Round as in Torch.
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    token = tl.program_id(1)
    Output += token * WIDTH
    Norm += token * WIDTH * BRANCHES
    Mix += token * WIDTH * BRANCHES
    index = tl.arange(0, BRANCHES)[:, None] * WIDTH + col[None, :]
    dtype: tl.constexpr = Norm.dtype.element_ty
    norm = tl.load(Norm + index).to(tl.float32)
    weight = tl.sigmoid(tl.load(Mix + index).to(tl.float32)).to(dtype).to(tl.float32)
    weighted = (norm * weight).to(dtype).to(tl.float32)
    tl.store(Output + col, tl.sum(weighted, 0) / BRANCHES)


@triton.jit
def _inject(Block, Residual, Weights, Output, WIDTH: tl.constexpr, BRANCHES: tl.constexpr, TILE: tl.constexpr):
    # Output [token][residual branch][channel]. Each CTA updates a channel tile.
    branch = tl.program_id(0)
    channel = tl.program_id(1) * TILE + tl.arange(0, TILE)
    offset = branch * WIDTH + channel
    block = tl.load(Block + (branch // BRANCHES) * WIDTH + channel, channel < WIDTH, 0).to(tl.float32)
    weight = tl.load(Weights + branch).to(tl.float32)
    residual = tl.load(Residual + offset, channel < WIDTH, 0).to(tl.float32)
    injection = (block * weight).to(Output.dtype.element_ty).to(tl.float32)
    tl.store(Output + offset, residual + injection, channel < WIDTH)


def inject_residual(block: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    width, branches = block.shape[-1], weights.shape[-1]
    result = torch.empty_like(residual)
    if not weights.numel():
        return result
    _inject[(weights.numel(), triton.cdiv(width, 256))](
        block, residual, weights, result, width, branches, 256, num_warps=4, enable_fp_fusion=False,
    )
    return result


@triton.jit
def _bf16_gemv(W, X, Y, K: tl.constexpr, N: tl.constexpr, ROWS: tl.constexpr, TILE: tl.constexpr,
               TOKENS: tl.constexpr = 1):
    # Dense [output row][input channel]. Each CTA reduces ROWS dot products across K.
    # Grid [row tile][token], identical reduction for each input vector.
    token = tl.program_id(0) % TOKENS
    X += token * K
    Y += token * N
    row = (tl.program_id(0) // TOKENS) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, TILE)
    accum = tl.full((ROWS, TILE), 0.0, tl.float32)
    for start in range(0, K, TILE):
        index = start + col
        weight = tl.load(W + row[:, None] * K + index[None, :], row[:, None] < N, 0).to(tl.float32)
        value = tl.load(X + index).to(tl.float32)
        accum = tl.fma(weight, value[None, :], accum)
    tl.store(Y + row, tl.sum(accum, 1), row < N)


def bf16_hyper_projection(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    rows, width = weight.shape
    tile = 512 if width >= 1024 else min(width, 256)
    rows_per_cta = 2 if tile == 512 else 4
    output = x.new_empty((*x.shape[:-1], rows))
    tokens = x.numel() // width
    if tokens:
        _bf16_gemv[(tokens * triton.cdiv(rows, rows_per_cta),)](
            weight, x.contiguous(), output, width, rows, rows_per_cta, tile, tokens, num_warps=4,
        )
    return output


@triton.jit
def _hc_mean_square(X, Variance, tiles, EPS: tl.constexpr):
    # X [token][4 branches][16 tiles x 32 lanes x 4 channels] -> [token][branch]
    # One wave per branch. Keep four independent FP32 sums as in HIP Torch.
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    a = tl.full((32,), 0.0, tl.float32)
    b = tl.full((32,), 0.0, tl.float32)
    c = tl.full((32,), 0.0, tl.float32)
    d = tl.full((32,), 0.0, tl.float32)
    # The runtime loop bound avoids fully unrolling 16 loads (72 VGPRs on gfx1151).
    for i in tl.range(0, tiles, loop_unroll_factor=8):
        x = tl.load(X + row * 2048 + i * 128 + tl.arange(0, 128)).to(tl.float32)
        even, odd = tl.split(tl.reshape(x, (64, 2)))
        x0, x2 = tl.split(tl.reshape(even, (32, 2)))
        x1, x3 = tl.split(tl.reshape(odd, (32, 2)))
        a += x0 * x0
        b += x1 * x1
        c += x2 * x2
        d += x3 * x3
    # Torch shuffles 1,2,4,8,16. Triton reduces 8,4,2,1,16 on this wave.
    order = (lane & 16) | ((lane & 1) << 3) | ((lane & 2) << 1) | ((lane & 4) >> 1) | ((lane & 8) >> 3)
    total = tl.sum(tl.gather(a + b + c + d, order, axis=0), 0)
    tl.store(Variance + row, total * (1.0 / 2048.0) + EPS)


@triton.jit
def _hc_scale(X, Weight, Inv, Out):
    # X, Out [token][4 branches][2048] and Weight [4][2048]. One CTA per 512 channels.
    pos = tl.program_id(0) * 512 + tl.arange(0, 512)
    x = tl.load(X + pos).to(tl.float32)
    w = tl.load(Weight + pos % 8192).to(tl.float32)
    inv = tl.load(Inv + pos // 2048)
    tl.store(Out + pos, (x * inv) * (1.0 + w))


def _hc_variance(x: torch.Tensor, eps: float) -> torch.Tensor:
    rows = x.numel() // 2048
    variance = x.new_empty(rows, dtype=torch.float32)
    _hc_mean_square[(rows,)](x, variance, 16, eps, num_warps=1, enable_fp_fusion=False)
    return variance


@triton.jit
def _prefill_mix(Norm, Scores, Out):
    # Norm, Scores [token][4 branches][16 x 128] -> Out [token][16 x 128]
    # One CTA owns the same 128 contiguous channels in all four branches.
    tile = tl.program_id(0)
    channel = (tile % 16) * 128 + tl.arange(0, 128)
    base = (tile // 16) * 8192 + channel
    # Torch starts from positive zero, including when all products are -0.
    total = tl.full((128,), 0.0, tl.float32)
    for branch in tl.static_range(4):
        score = tl.load(Scores + base + branch * 2048).to(tl.float32)
        x = tl.load(Norm + base + branch * 2048).to(tl.float32)
        gate = tl.div_rn(1.0, 1.0 + libdevice.exp(-score)).to(tl.bfloat16)
        product = (x * gate.to(tl.float32)).to(tl.bfloat16)
        total += product.to(tl.float32)
    tl.store(Out + tile * 128 + tl.arange(0, 128), total * 0.25)


@triton.jit
def _prefill_inject(Block, Residual, Weights, Out):
    # Block [token][8 x 256] x Weights [token][4] + Residual [token][4][8 x 256]
    # Each CTA reuses one 256-channel block tile across all four output branches.
    tile = tl.program_id(0)
    lane = tl.arange(0, 256)
    base = (tile // 8) * 8192 + (tile % 8) * 256 + lane
    x = tl.load(Block + tile * 256 + lane).to(tl.float32)
    for branch in tl.static_range(4):
        w = tl.load(Weights + (tile // 8) * 4 + branch).to(tl.float32)
        r = tl.load(Residual + base + branch * 2048).to(tl.float32)
        product = (x * w).to(tl.bfloat16)
        tl.store(Out + base + branch * 2048, r + product.to(tl.float32))


def _prefill_layout(x: torch.Tensor) -> bool:
    return (x.ndim == 3 and x.shape[0] == 1 and 4 <= x.shape[1] <= 2048 and x.shape[2] == 8192
            and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous())


def _launch_mix(norm: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    out = norm.new_empty((1, norm.shape[1], 2048))
    _prefill_mix[(norm.shape[1] * 16,)](norm, scores, out, num_warps=4, enable_fp_fusion=False)
    return out


def _launch_inject(block: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(residual)
    _prefill_inject[(block.shape[1] * 8,)](block, residual, weights, out, num_warps=4, enable_fp_fusion=False)
    return out


def _add_block(block: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # After attention has advanced the cache we can only fall back locally.
    if (_prefill_layout(residual) and block.shape == (1, residual.shape[1], 2048)
            and weights.shape == (1, residual.shape[1], 4)
            and all(t.device == residual.device and t.dtype == residual.dtype and t.is_contiguous()
                    for t in (block, weights))):
        return _launch_inject(block, residual, weights)
    return residual + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


class HyperPrefillLayer(nn.Module):
    """Keep the two residual additions outside the mixers, as in Qwen4MoeTextDecoderLayer."""

    def __init__(self, reference: nn.Module) -> None:
        super().__init__()
        self.reference = reference
        self.prefill_inject = True

    def __getattr__(self, name: str) -> Any:
        # Segmented Decode addresses these children directly.
        if name in ("attn_hyper_connection", "mlp_hyper_connection", "linear_attn", "self_attn", "mlp", "ple", "layer_type"):
            return getattr(self.reference, name)
        return super().__getattr__(name)

    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None, conv_mask: torch.Tensor | None = None,
        cache: Any = None, ple_input_ids: torch.Tensor | None = None, **kwargs: Any,
    ) -> torch.Tensor:
        layer = self.reference
        if (not self.prefill_inject or self.training or torch.is_grad_enabled()
                or "past_key_values" in kwargs or not _prefill_layout(hidden_states)):
            # Passing cache=None would override the deprecated past_key_values alias.
            if cache is not None:
                kwargs["cache"] = cache
            return layer(hidden_states, position_embeddings, attention_mask=attention_mask,
                         conv_mask=conv_mask, ple_input_ids=ple_input_ids, **kwargs)
        if layer.ple is not None:
            hidden_states = hidden_states + layer.ple(hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs)
        x, residual, weights = layer.attn_hyper_connection(hidden_states)
        if layer.layer_type == "linear_attention":
            block = layer.linear_attn(x, cache=cache, attention_mask=conv_mask, **kwargs)
        else:
            block, _ = layer.self_attn(x, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
        x = _add_block(block, residual, weights)
        x, residual, weights = layer.mlp_hyper_connection(x)
        return _add_block(layer.mlp(x), residual, weights)


class HyperPrefillNorm(nn.Module):
    """Fuse only the grouped normalization inside the reference HC mixer on gfx1151."""

    def __init__(self, reference: nn.Module) -> None:
        super().__init__()
        self.reference = reference
        self.enabled = True

    @property
    def weight(self) -> torch.Tensor:
        return self.reference.weight

    @property
    def eps(self) -> float:
        return self.reference.eps

    def _fused(self, x: torch.Tensor) -> torch.Tensor:
        # Native Triton rsqrt can change the final BF16 rounding.
        inv = torch.rsqrt(_hc_variance(x, self.eps))
        out = torch.empty_like(x)
        _hc_scale[(x.numel() // 512,)](x, self.weight, inv, out, num_warps=4, enable_fp_fusion=False)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # With fewer than 16 output rows HIP Torch uses a different reduction tree.
        if (self.enabled and not self.training and not torch.is_grad_enabled()
                and _prefill_layout(x)
                and self.reference.group_size == 2048 and self.weight.shape == (8192,)
                and x.device == self.weight.device and x.dtype == self.weight.dtype
                and self.weight.is_contiguous()):
            return self._fused(x)
        return self.reference(x)


class FusedHyperConnection(nn.Module):
    """Share a projection for rank/injection and fuse the surrounding pointwise stages."""

    def __init__(self, reference: nn.Module, *, bf16_gemv: bool = False, prefill_norm: bool = False) -> None:
        super().__init__()
        self.reference = reference
        self.bf16_gemv = bf16_gemv
        self.prefill_mix = prefill_norm
        if prefill_norm:
            reference.hc_norm = HyperPrefillNorm(reference.hc_norm)
        down = reference.input_mix_weight_down
        from .qwen4_q8 import Q8Projection, join_projections

        self.rank = down.codes.shape[0] if isinstance(down, Q8Projection) else down.weight.shape[0]
        self.branches = reference.hc_count
        self.width = reference.hidden_size
        inject = reference.block_inject_weight
        self.joined = None
        merged = None
        if inject is not None:
            if isinstance(down, Q8Projection):
                self.joined = join_projections(down, inject)
            else:
                merged = torch.cat((down.weight, inject.weight))
                down.weight = nn.Parameter(merged[:self.rank], requires_grad=False)
                inject.weight = nn.Parameter(merged[self.rank:], requires_grad=False)
        self.register_buffer("merged", merged, persistent=False)

    def forward(
        self, x: torch.Tensor, *, verify: bool = False,
        injection: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.reference
        if (self.prefill_mix and not verify and injection is None and not self.training
                and not torch.is_grad_enabled() and self.branches == 4 and self.width == 2048 and _prefill_layout(x)):
            return self._prefill(x)
        tokens = x.shape[1] if verify else 1
        if injection is not None:
            block, weights = injection
            if (x.shape != (1, 1, self.width * self.branches) or block.shape != (1, 1, self.width)
                    or weights.shape != (1, 1, self.branches)
                    or any(t.device != x.device or t.dtype != x.dtype or not t.is_contiguous()
                           for t in (x, block, weights))):
                raise ValueError("expected a single contiguous attention block and matching residual branches")
        if (x.shape != (1, tokens, self.width * self.branches) or not x.is_cuda or x.dtype != torch.bfloat16
                or self.width % 128 or self.width & (self.width - 1)
                or self.rank & (self.rank - 1) or self.branches & (self.branches - 1)):
            if injection is not None:
                block, weights = injection
                x = x + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
            return layer(x)
        block, weights = injection if injection is not None else (None, None)
        updated = torch.empty_like(x) if injection is not None else None
        norm = torch.empty_like(x)
        _normalize[(tokens * self.branches,)](
            x, layer.hc_norm.weight, norm, self.width, self.branches, layer.hc_norm.eps,
            block, weights, updated, num_warps=4,
        )
        if updated is not None:
            x = updated
        if self.joined is not None:
            projection = self.joined(norm, verify=verify)
        elif self.merged is not None:
            projection = self._project(norm, self.merged)
        else:
            projection = self._linear(layer.input_mix_weight_down, norm)
        rank = x.new_empty((1, tokens, self.rank))
        inject = x.new_empty((1, tokens, self.branches))
        _gates[(tokens,)](
            projection, rank, inject, self.rank, self.branches, layer.block_inject_weight is not None, num_warps=4,
        )
        mixed = self._linear(layer.input_mix_weight_up, rank)
        output = x.new_empty((1, tokens, self.width))
        _mix[(self.width // 128, tokens)](norm, mixed, output, self.width, self.branches, 128, num_warps=4)
        if layer.block_inject_weight is None:
            return output
        return output, x, inject

    def _prefill(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.reference
        norm = layer.hc_norm(x)
        rank = F.silu(layer.input_mix_weight_down(norm) / 4)
        scores = layer.input_mix_weight_up(rank)
        if (_prefill_layout(norm) and scores.shape == norm.shape and scores.dtype == norm.dtype
                and scores.device == norm.device and scores.is_contiguous()):
            mixed = _launch_mix(norm, scores)
        else:
            mixed = (torch.sigmoid(scores) * norm).unflatten(-1, (4, 2048)).mean(-2)
        if layer.block_inject_weight is None:
            return mixed
        return mixed, x, 2 * torch.sigmoid(layer.block_inject_weight(norm) / 4)

    def _project(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.bf16_gemv:
            return bf16_hyper_projection(x, weight)
        return F.linear(x, weight)

    def _linear(self, layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
        if isinstance(layer, nn.Linear):
            return self._project(x, layer.weight)
        return layer(x, verify=x.shape[1] > 1)
