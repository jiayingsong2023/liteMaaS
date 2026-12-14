"""Two fixed HIP graphs around the variable-length QSA ranking operation."""

from typing import Any

import torch
from torch import nn
import triton
from triton import language as tl
from triton.language.extra import libdevice

from .qwen4_hyper import FusedHyperConnection, inject_residual
from .qwen4_int8 import _q8_wave_row, _quantize32, integer_projection, integer_q8_projection_from_codes
from .qwen4_q4k import _combine, resident_routing
from .qwen4_qsa import _expand_index_groups, _rank_index_groups, indexed_attention, pool_index_group


@triton.jit
def _shared_gate(X, W, Y, WIDTH: tl.constexpr, UNROLL: tl.constexpr):
    # One wave per input [row | 512 words of 4 BF16 lanes].
    # rocBLAS on gfx1151 uses a single ordered FP32 accumulator for this shape.
    # Load consecutive words together without changing the order of the FMAs.
    row = tl.program_id(0)
    acc = tl.full((), 0.0, tl.float32)
    for start in range(0, WIDTH // 4, UNROLL):
        for i in tl.static_range(UNROLL):
            x = tl.load(X + row * (WIDTH // 4) + start + i)
            w = tl.load(W + start + i)
            for lane in tl.static_range(4):
                a = ((x >> (16 * lane)).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
                b = ((w >> (16 * lane)).to(tl.uint32) << 16).to(tl.float32, bitcast=True)
                acc = tl.fma(a, b, acc)
    tl.store(Y + row, acc)


def shared_gate(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project contiguous BF16 rows with the shared expert's one-row gate."""
    if (x.ndim != 2 or x.shape[1] != 2048 or weight.shape != (1, 2048)
            or x.dtype != torch.bfloat16 or weight.dtype != x.dtype
            or not x.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("expected contiguous BF16 rows and a 1 x 2048 gate")
    out = x.new_empty((x.shape[0], 1))
    if x.shape[0]:
        _shared_gate[(x.shape[0],)](x.view(torch.uint64), weight.view(torch.uint64), out, 2048, 16, num_warps=1)
    return out


@triton.jit
def _add_shared(Routed, Shared, Gate, Output, TILE: tl.constexpr):
    # [token][2048 channels]. Each CTA adds one tile to the routed sum.
    row = tl.program_id(1)
    i = row * 2048 + tl.program_id(0) * TILE + tl.arange(0, TILE)
    z = tl.load(Gate + row).to(tl.float32)
    gate = tl.div_rn(1.0, 1.0 + libdevice.exp(-z)).to(tl.bfloat16).to(tl.float32)
    weighted = (tl.load(Shared + i).to(tl.float32) * gate).to(tl.bfloat16)
    tl.store(Output + i, tl.load(Routed + i).to(tl.float32) + weighted.to(tl.float32))


def add_shared(routed: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    if (routed.ndim != 2 or routed.shape[1] != 2048 or routed.shape != shared.shape
            or gate.shape != (routed.shape[0], 1)
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous() for t in (routed, shared, gate))):
        raise ValueError("expected BF16 expert outputs with one scalar gate per token")
    output = torch.empty_like(routed)
    if routed.shape[0]:
        _add_shared[(16, routed.shape[0])](routed, shared, gate, output, 128, num_warps=2, enable_fp_fusion=False)
    return output


@triton.jit
def _shared_projection(X, GateWeight, Gate, Weights, Factors, Codes, Scales, Proj):
    # Grid [ordered gate | 512 gate rows | 512 up rows].
    # One wave per CTA. The scalar gate overlaps independent Q8 dot products.
    if tl.program_id(0) == 0:
        _shared_gate(X, GateWeight, Gate, 2048, 8)
        return
    _q8_wave_row(Weights, Factors, Codes, Scales, Proj, tl.program_id(0) - 1, 2048, ".cg")


def _resident_mlp(
    mlp: nn.Module, x: torch.Tensor, injection: tuple[torch.Tensor, torch.Tensor] | None,
) -> torch.Tensor:
    """One 2048-wide row, eight resident Q4_K routes and one Q8 shared expert."""
    _, scores, routes = mlp.gate(x)
    experts = mlp.experts
    packed = experts.packed
    packed.hits += routes.numel()
    routing = resident_routing(routes, experts.layer * packed.resident_experts)
    gate_up = x.new_empty((routes.numel(), 1024))
    codes, scales = integer_projection(x, packed.slab, routing, gate_up, tune_rows=experts.tune_rows)
    routed = x.new_empty((routes.numel(), 2048))
    integer_projection(
        gate_up, packed.slab, routing, routed, offset=1024 * (2048 // 256 * 144),
        shared=False, fused_swiglu=True, tune_rows=experts.tune_rows,
    )

    joined = mlp.shared_expert.joined
    down = mlp.shared_expert.reference.down_proj
    gate = x.new_empty((1, 1))
    projected = x.new_empty((1, 1024))
    _shared_projection[(1025,)](
        x.view(torch.uint64), mlp.shared_expert_gate.weight.view(torch.uint64), gate,
        joined.codes.view(torch.uint32), joined.scales, codes, scales, projected, num_warps=1,
    )
    # All readers have consumed the 2048-wide row. Reuse its storage for the
    # 512-wide SwiGLU input, retaining both intermediate BF16 roundings.
    _quantize32[(1, 16)](projected, codes, scales, None, 512, WITH_SUMS=False, SWIGLU=True, num_warps=1)
    shared = torch.empty_like(x)
    integer_q8_projection_from_codes(codes, scales, down.codes, down.scales, shared, wave=True)
    residual, inject = injection if injection is not None else (None, None)
    out = torch.empty_like(x if residual is None else residual)
    _combine[(8,)](
        routed, routing, scores, out, 2048, routes.numel(), 256, shared, gate,
        residual, inject, num_warps=4, enable_fp_fusion=False,
    )
    return out


def decode_mlp(
    mlp: nn.Module, hidden: torch.Tensor, *, injection: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Use the ordered gate only within the optimized Decode graphs."""
    x = hidden.view(-1, hidden.shape[-1])
    if injection is not None:
        residual, weights = injection
        if (weights.shape != (1, 1, 4) or residual.shape != (1, 1, 8192) or x.shape != (1, 2048)
                or any(t.device != x.device or t.dtype != x.dtype or not t.is_contiguous() for t in injection)):
            raise ValueError("expected a single 2048-wide MoE row and four contiguous residual branches")
    if x.shape[0] == 1:
        joined = getattr(mlp.shared_expert, "joined", None)
        if (joined is not None and joined.wave_decode and joined.codes.shape == (1024, 2048)
                and mlp.experts.activation_bits == "all" and mlp.experts.device_routing
                and mlp.experts.down.shape[-1] == 512):
            output = _resident_mlp(mlp, x, injection)
            return output.view_as(hidden) if injection is None else output
        shared = mlp.shared_expert(x)
        _, scores, routes = mlp.gate(x)
        routed = mlp.experts(x, routes, scores)
    else:
        shared = mlp.shared_expert(x, verify=True)
        parts = []
        for row in x.split(1):
            _, scores, routes = mlp.gate(row)
            parts.append(mlp.experts(row, routes, scores))
        routed = torch.cat(parts)
    gate = shared_gate(x, mlp.shared_expert_gate.weight)
    output = add_shared(routed, shared, gate).view_as(hidden)
    return output if injection is None else inject_residual(output, *injection)


def finish_mlp(
    layer: nn.Module, block: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor,
    *, fuse: bool,
) -> torch.Tensor:
    """Consume the attention output and update both residuals in the scalar graph."""
    mix = layer.mlp_hyper_connection
    if (fuse and block.shape == (1, 1, 2048) and weights.shape == (1, 1, 4)
            and isinstance(mix, FusedHyperConnection)):
        hidden, residual, weights = mix(residual, injection=(block, weights))
        return decode_mlp(layer.mlp, hidden, injection=(residual, weights))
    hidden = inject_residual(block, residual, weights)
    hidden, residual, weights = mix(hidden, verify=True) if block.shape[1] > 1 else mix(hidden)
    return inject_residual(decode_mlp(layer.mlp, hidden), residual, weights)


@triton.jit
def _ordered_squares(X, head, STRIDE: tl.constexpr, WIDTH: tl.constexpr, HEADS: tl.constexpr):
    # [row][32 lanes x 4 channels | optional 128 channels], one wave per row.
    lane = tl.arange(0, 32)
    base = head * STRIDE + lane * 4
    left = tl.full((32,), 0.0, tl.float32)
    right = tl.full((32,), 0.0, tl.float32)
    for i in tl.static_range(4):
        x = tl.load(X + base + i).to(tl.float32)
        square = x * x
        if WIDTH == 256:
            y = tl.load(X + base + 128 + i).to(tl.float32)
            if HEADS == 2:
                # K uses two independent waves before the final reduction.
                right += y * y
            else:
                # Q combines the two vectors elementwise first.
                square += y * y
        left += square
    # Torch combines lane pairs in order 1,2,4,8,16. Reverse the low four
    # lane bits to compensate for Triton's 8,4,2,1,16 wave reduction.
    order = (lane & 16) | ((lane & 1) << 3) | ((lane & 2) << 1) | ((lane & 4) >> 1) | ((lane & 8) >> 3)
    return tl.sum(tl.gather(left + right, order, axis=0), 0)


@triton.jit
def _head_variance(X, Output, STRIDE: tl.constexpr, WIDTH: tl.constexpr, HEADS: tl.constexpr, EPS: tl.constexpr):
    # X [head][32 lanes x 4 BF16 channels | optional 128 channels | optional gate].
    # One wave per head. Match the Torch HIP mean kernel's four-value vectors.
    head = tl.program_id(0)
    total = _ordered_squares(X, head, STRIDE, WIDTH, HEADS)
    tl.store(Output + head, total / WIDTH + EPS)


@triton.jit
def _normalize_rotate(X, W, C, S, Inv, Out, STRIDE: tl.constexpr, WIDTH: tl.constexpr, ROT: tl.constexpr):
    # X [head][width | optional gate]. Each CTA normalizes a head and
    # rotates paired channels [0..ROT/2 | ROT/2..ROT] with BF16 products.
    head = tl.program_id(0)
    i = tl.arange(0, WIDTH)
    j = i ^ (ROT // 2)
    inv = tl.load(Inv + head)
    row = X + head * STRIDE
    a = (tl.load(row + i).to(tl.float32) * inv * (1.0 + tl.load(W + i).to(tl.float32))).to(tl.bfloat16)
    b = (tl.load(row + j).to(tl.float32) * inv * (1.0 + tl.load(W + j).to(tl.float32))).to(tl.bfloat16)
    c = tl.load(C + i, i < ROT, 0).to(tl.float32)
    s = tl.load(S + i, i < ROT, 0).to(tl.float32)
    left = (a.to(tl.float32) * c).to(tl.bfloat16)
    right = (b.to(tl.float32) * tl.where(i < ROT // 2, -s, s)).to(tl.bfloat16)
    y = left.to(tl.float32) + right.to(tl.float32)
    tl.store(Out + head * WIDTH + i, tl.where(i < ROT, y, a.to(tl.float32)))


def normalize_rotate(
    x: torch.Tensor, norm: nn.Module, rotary: tuple[torch.Tensor, torch.Tensor], *, ordered_rms: bool = False,
) -> torch.Tensor:
    """Keep Torch's reduction tree and inverse RMS, then fuse the pointwise work."""
    if (x.shape[:2] != (1, 1) or x.ndim != 4 or x.stride(-1) != 1 or x.shape[-1] not in (128, 256)
            or norm.weight.shape != (x.shape[-1],) or not norm.weight.is_contiguous()
            or x.dtype != torch.bfloat16 or any(t.shape != (1, 1, 64) or t.stride(-1) != 1
                                                or t.dtype != x.dtype for t in rotary)):
        raise ValueError("expected single-token BF16 QSA heads and 64 rotary channels")
    heads, width = x.shape[-2:]
    if ordered_rms and (heads, width) in ((4, 128), (16, 256), (2, 256)):
        variance = x.new_empty(heads, dtype=torch.float32)
        _head_variance[(heads,)](
            x, variance, x.stride(-2), width, heads, norm.eps, num_warps=1, enable_fp_fusion=False,
        )
    else:
        variance = x.float().pow(2).mean(-1, keepdim=True) + norm.eps
    inv = torch.rsqrt(variance)
    y = torch.empty_like(x, memory_format=torch.contiguous_format)
    _normalize_rotate[(x.shape[-2],)](
        x, norm.weight, *rotary, inv, y, x.stride(-2), x.shape[-1], rotary[0].shape[-1],
        num_warps=1, enable_fp_fusion=False,
    )
    return y


class SparseQSAGraph:
    """One QSA layer in sequential, unpadded generation with a private cache."""

    def __init__(
        self, layer: nn.Module, cached: Any, capacity: int, x: torch.Tensor, position: torch.Tensor,
        rotary: tuple[torch.Tensor, torch.Tensor], *, source: "SparseQSAGraph | None" = None,
        ordered_rms: bool = False, fuse_mlp_residuals: bool = False,
    ) -> None:
        self.tokens = position.numel()
        self.ordered_rms = ordered_rms
        self.fuse_mlp_residuals = fuse_mlp_residuals
        self.layer = layer
        self.indexer = layer.self_attn.reference.indexer
        self.ratio = self.indexer.compress_ratio
        self.dim = self.indexer.index_head_dim
        self.budget = self.indexer.token_budget
        self.x = torch.zeros_like(x)
        self.position = position
        self.rotary = rotary
        # Fixed buffers retain addresses across requests. Only visible rows are read.
        # K/V [1, heads, capacity, dim], tail [1, ratio, key | cos | sin].
        keys = cached.keys
        self.page_table = getattr(cached, "page_table", None)
        self.paging: dict[str, Any] = {}
        self.write_position = position
        if source is None:
            if self.page_table is None:
                self.k = keys.new_empty((1, keys.shape[1], capacity, keys.shape[3]))
                self.v = torch.empty_like(self.k)
            else:
                self.k, self.v = keys, cached.values
                self.write_position = cached.lease.pool.positions[cached.lease.slot]
                self.paging = dict(page_table=self.page_table, page_size=cached.page_size,
                                   logical_length=self.page_table.numel() * cached.page_size)
            self.tail = torch.empty_like(cached.compression_tails["indexer"])
            self.pooled = keys.new_empty((1, capacity // self.ratio, self.dim), dtype=torch.float32)
        else:
            if self.page_table is not None:
                raise ValueError("paged QSA requires scalar Decode")
            self.k, self.v, self.tail, self.pooled = source.k, source.v, source.tail, source.pooled
        self.indices = keys.new_full((1, self.tokens, self.budget + self.ratio - 1), -1, dtype=torch.int32)
        self.front = torch.cuda.CUDAGraph()
        self.back = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(x.device)
        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                self._prepare()
                self._finish()
        current.wait_stream(stream)
        with torch.cuda.graph(self.front, stream=stream):
            self._prepare()
        with torch.cuda.graph(self.back, stream=stream):
            self.output = self._finish()
        current.wait_stream(stream)
        if source is None:
            self.seed(cached)

    def seed(self, cached: Any) -> None:
        length = cached.keys.shape[2] if self.page_table is None else cached.get_seq_length()
        count = length // self.ratio
        if self.page_table is None:
            self.k[:, :, :length].copy_(cached.keys)
            self.v[:, :, :length].copy_(cached.values)
        elif self.page_table.data_ptr() != cached.page_table.data_ptr() or self.k.data_ptr() != cached.keys.data_ptr():
            raise ValueError("captured Graph cannot switch page arenas or table addresses")
        self.tail.copy_(cached.compression_tails["indexer"])
        self.pooled[:, :count].copy_(cached.compressed_states["indexer"][:, :count])

    def _prepare(self) -> None:
        verify = self.tokens > 1
        mix = self.layer.attn_hyper_connection
        hidden, _, self.inject = mix(self.x, verify=True) if verify else mix(self.x)
        attention = self.layer.self_attn.reference
        q, k, v, self.gate = self.layer.self_attn.project(hidden, verify=verify)
        self.q = self._rotate(q, attention.q_norm).transpose(1, 2)
        k = self._rotate(k, attention.k_norm).transpose(1, 2)
        self.k.index_copy_(2, self.write_position, k)
        self.v.index_copy_(2, self.write_position, v)
        project = self.indexer.index_qk_proj
        projected = project(hidden) if not verify else torch.cat([project(row) for row in hidden.split(1, 1)], 1)
        q, key = projected.split((self.indexer.index_n_heads * self.dim, self.dim), dim=-1)
        self.query = self._rotate(q.view(1, self.tokens, -1, self.dim), self.indexer.q_layernorm).float()
        self.current = torch.cat((key, *self.rotary), dim=-1)

    def _rotate(self, x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
        if self.tokens == 1:
            return normalize_rotate(x, norm, self.rotary, ordered_rms=self.ordered_rms)
        cos, sin = self.rotary
        return torch.cat([
            normalize_rotate(row, norm, (c, s))
            for row, c, s in zip(x.split(1, 1), cos.split(1, 1), sin.split(1, 1), strict=True)
        ], 1)

    def select(self, length: int, offset: int = 0) -> torch.Tensor:
        count, tail = divmod(length, self.ratio)
        slot = (length - 1) % self.ratio
        self.tail[:, slot:slot + 1].copy_(self.current[:, offset:offset + 1])
        if not tail:
            pooled = pool_index_group(self.indexer, self.tail, self.rotary[0].shape[-1])
            self.pooled[:, count - 1:count].copy_(pooled)
        # Preserve the score matrix width and Top-k sentinel even for tied ranks.
        scores = torch.matmul(self.query[:, offset:offset + 1], self.pooled[:, :count].transpose(-1, -2).unsqueeze(1))
        groups = _rank_index_groups(scores, self.dim, tail, self.budget // self.ratio)
        return _expand_index_groups(groups, self.ratio, count, tail, fused=True)

    def _finish(self) -> torch.Tensor:
        attention = self.layer.self_attn.reference
        parts = [
            indexed_attention(self.q[:, :, i:i + 1].contiguous(), self.k, self.v,
                              self.indices[:, i:i + 1], attention.scaling, position=self.position[i:i + 1],
                              **self.paging)
            for i in range(self.tokens)
        ]
        out = parts[0] if self.tokens == 1 else torch.cat(parts, 1)
        gated = out.flatten(2) * self.gate.reshape(1, self.tokens, -1).sigmoid()
        hidden = attention.o_proj(gated) if self.tokens == 1 else attention.o_proj(gated, verify=True)
        return finish_mlp(self.layer, hidden, self.x, self.inject, fuse=self.fuse_mlp_residuals)

    def replay(self, x: torch.Tensor, length: int) -> torch.Tensor:
        self.x.copy_(x)
        self.front.replay()
        for i in range(self.tokens):
            self.indices[:, i:i + 1].copy_(self.select(length + i, i))
        self.back.replay()
        return self.output
