"""Gated DeltaNet execution for cached batch-one inference."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn import functional as F
import triton
from triton import language as tl
from triton.language.extra import libdevice

if TYPE_CHECKING:
    from .qwen4_gdn_prefill import PairedPrefillScanGraph


@triton.jit
def _recurrent(
    Q, K, V, G, Beta, State, NewState, Out, GROUP: tl.constexpr, DIM: tl.constexpr, TILE: tl.constexpr,
    ADJACENT: tl.constexpr,
):
    # State [value head][key row][value column], contiguous value columns.
    # A CTA processes one head and TILE value columns across all key rows.
    # In sparse Decode, adjacent CTAs visit adjacent column tiles of the same
    # head. Preserve the 128x8 tile and reduction order within each CTA.
    head = tl.program_id(1) if ADJACENT else tl.program_id(0)
    column_tile = tl.program_id(0) if ADJACENT else tl.program_id(1)
    lane_k = tl.arange(0, DIM)
    lane_v = column_tile * TILE + tl.arange(0, TILE)
    qk_offset = head // GROUP * DIM + lane_k
    q = tl.load(Q + qk_offset).to(tl.float32)
    k = tl.load(K + qk_offset).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1e-6) * (DIM ** -0.5)
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1e-6)
    state_offset = head * DIM * DIM + lane_k[:, None] * DIM + lane_v[None, :]
    decay = tl.exp(tl.load(G + head))
    state = tl.load(State + state_offset) * decay
    prediction = tl.sum(state * k[:, None], axis=0)
    v = tl.load(V + head * DIM + lane_v).to(tl.float32)
    delta = (v - prediction) * tl.load(Beta + head).to(tl.float32)
    state = state + k[:, None] * delta[None, :]
    tl.store(NewState + state_offset, state)
    tl.store(Out + head * DIM + lane_v, tl.sum(state * q[:, None], axis=0))


@triton.jit
def _convolution(X, State, W, Y, CHANNELS: tl.constexpr, TILE: tl.constexpr):
    # Each channel has a four-token cached row. One CTA tiles channels.
    ch = tl.program_id(0) * TILE + tl.arange(0, TILE)
    lag = tl.arange(0, 4)
    live = ch < CHANNELS
    old = tl.load(State + ch[:, None] * 4 + tl.minimum(lag + 1, 3)[None, :], live[:, None], 0)
    x = tl.load(X + ch, live, 0)
    updated = tl.where(lag[None, :] == 3, x[:, None], old)
    weight = tl.load(W + ch[:, None] * 4 + lag[None, :], live[:, None], 0)
    value = tl.sum(updated.to(tl.float32) * weight.to(tl.float32), axis=1)
    value = value.to(Y.dtype.element_ty).to(tl.float32)
    tl.store(State + ch[:, None] * 4 + lag[None, :], updated, live[:, None])
    tl.store(Y + ch, value * tl.sigmoid(value), live)


def decode_convolution(hidden: torch.Tensor, state: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    channels = hidden.shape[1]
    result = torch.empty_like(hidden, memory_format=torch.contiguous_format)
    _convolution[(triton.cdiv(channels, 128),)](hidden, state, weight, result, channels, 128, num_warps=4)
    return result


@triton.jit
def _gdn_gates(X, Alpha, Beta, Bias, Decay, G, B, WIDTH: tl.constexpr):
    # Each CTA owns one recurrent head and reduces both input rows across WIDTH.
    head = tl.program_id(0)
    channel = tl.arange(0, WIDTH)
    offset = head * WIDTH + channel
    x = tl.load(X + channel).to(tl.float32)
    a = tl.sum(x * tl.load(Alpha + offset).to(tl.float32), 0).to(X.dtype.element_ty).to(tl.float32)
    b = tl.sum(x * tl.load(Beta + offset).to(tl.float32), 0).to(X.dtype.element_ty).to(tl.float32)
    biased = a + tl.load(Bias + head).to(tl.float32)
    softplus = tl.maximum(biased, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(biased)))
    tl.store(G + head, -tl.exp(tl.load(Decay + head)) * softplus)
    tl.store(B + head, tl.sigmoid(b))


def decode_gates(
    hidden: torch.Tensor, alpha: torch.Tensor, beta: torch.Tensor, bias: torch.Tensor, decay: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, width = alpha.shape
    g = torch.empty((*hidden.shape[:-1], heads), dtype=torch.float32, device=hidden.device)
    b = hidden.new_empty(g.shape)
    _gdn_gates[(heads,)](hidden, alpha, beta, bias, decay, g, b, width, num_warps=4)
    return g, b


def recurrent_step(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    g: torch.Tensor, beta: torch.Tensor, state: torch.Tensor, *, inplace: bool = False, adjacent: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, dim = value.shape[-2:]
    group = heads // key.shape[-2]
    # Each CTA reads and writes only its own value columns. No other program
    # consumes their old contents during an append-only Decode step.
    fresh = state if inplace and state.is_contiguous() else torch.empty_like(state, memory_format=torch.contiguous_format)
    output = torch.empty_like(value, memory_format=torch.contiguous_format)
    tile = 8
    adjacent = adjacent and inplace
    grid = (dim // tile, heads) if adjacent else (heads, dim // tile)
    _recurrent[grid](
        query.contiguous(), key.contiguous(), value.contiguous(), g.contiguous(), beta.contiguous(),
        state.contiguous(), fresh, output, group, dim, tile, adjacent, num_warps=4, enable_fp_fusion=False,
    )
    return output, fresh


@triton.jit
def _gated_output_norm(Hidden, Gate, Weight, Output, EPS: tl.constexpr, SIGMOID: tl.constexpr):
    # Hidden/Gate [value head][128 channels]. One CTA normalizes one head.
    row = tl.program_id(0) * 128 + tl.arange(0, 128)
    x = tl.load(Hidden + row).to(tl.float32)
    z = tl.load(Gate + row).to(tl.float32)
    w = tl.load(Weight + tl.arange(0, 128)).to(tl.float32)
    variance = tl.sum(x * x, axis=0) * (1.0 / 128.0)
    # The reference rounds after RMS scaling and again after the BF16 weight multiply.
    normalized = (x * tl.rsqrt(variance + EPS)).to(tl.bfloat16).to(tl.float32)
    weighted = (normalized * w).to(tl.bfloat16).to(tl.float32)
    activated = tl.div_rn(1.0 if SIGMOID else z, 1.0 + libdevice.exp(-z))
    tl.store(Output + row, weighted * activated)


def decode_output_norm(
    hidden: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float, *, sigmoid: bool,
) -> torch.Tensor:
    output = torch.empty_like(hidden)
    _gated_output_norm[(hidden.shape[0],)](
        hidden, gate, weight, output, eps, sigmoid, num_warps=1, enable_fp_fusion=False,
    )
    return output


class SingleTokenGatedDeltaNet(nn.Module):
    """Dispatch fused Decode and optional multi-token Prefill."""

    def __init__(
        self, reference: nn.Module, *, fused_convolution: bool = False, join_projections: bool = False,
        fused_prefill: bool = False, prefill_scan_mode: str = "reference",
        prefill_scan_graph: PairedPrefillScanGraph | None = None,
        fused_output_norm: bool = False,
    ) -> None:
        super().__init__()
        self.reference = reference
        self.fused_convolution = fused_convolution
        self.fused_prefill = fused_prefill
        self.prefill_scan_mode = prefill_scan_mode
        self.prefill_scan_graph = prefill_scan_graph
        self.fused_output_norm = fused_output_norm
        self.joined = None
        if join_projections:
            from .qwen4_q8 import Q8Projection, join_projections as join_q8

            if isinstance(reference.in_proj_qkv, Q8Projection) and isinstance(reference.in_proj_z, Q8Projection):
                self.joined = join_q8(reference.in_proj_qkv, reference.in_proj_z)

    def forward(
        self, hidden_states: torch.Tensor, cache: Any = None, attention_mask: torch.Tensor | None = None,
        *, inplace_state: bool = False, adjacent: bool = True, **kwargs: Any,
    ) -> torch.Tensor:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_mask_to_padding_states

        layer = self.reference
        batch, length = hidden_states.shape[:2]
        verify = inplace_state and length > 1
        if (self.training or torch.is_grad_enabled() or cache is None or batch != 1 or length < 1
                or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda
                or layer.head_k_dim != 128 or layer.head_v_dim != 128
                or kwargs.get("cu_seq_lens_q") is not None
                or (length > 1 and not verify and (not self.fused_prefill or attention_mask is not None))):
            return layer(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        state = cache.get_recurrent_state(layer.layer_idx, state_idx=0)
        if verify and (state is None or not state.is_contiguous() or self.joined is None):
            raise ValueError("verification requires contiguous in-place GDN state and joint Q8 projections")
        if (cache.is_recording_past(layer.layer_idx) or (state is not None and state.dtype != torch.float32)
                or (length == 1 and state is None)):
            return layer(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        if length > 1 and not verify:
            return self._prefill(hidden_states, cache, state, **kwargs)

        x = apply_mask_to_padding_states(hidden_states, attention_mask)
        if self.joined is None:
            mixed, z = layer.in_proj_qkv(x), layer.in_proj_z(x)
        else:
            mixed, z = self.joined(x, global_cache=inplace_state, verify=verify).split(
                (2 * layer.key_dim + layer.value_dim, layer.value_dim), dim=-1,
            )
        # Project independent rows together. Conv and recurrence must see each
        # preceding token's rounded outputs in order, including the PLE layer.
        if verify:
            normalized = torch.cat([
                self._advance(row, qkv, gate, cache, state, True, adjacent)
                for row, qkv, gate in zip(x.split(1, 1), mixed.split(1, 1), z.split(1, 1), strict=True)
            ], dim=1)
            return layer.out_proj(normalized, global_cache=True, verify=True)
        normalized = self._advance(x, mixed, z, cache, state, inplace_state, adjacent, **kwargs)
        if inplace_state:
            from .qwen4_q8 import Q8Projection

            if isinstance(layer.out_proj, Q8Projection):
                return layer.out_proj(normalized, global_cache=True)
        return layer.out_proj(normalized)

    def _advance(
        self, x: torch.Tensor, mixed: torch.Tensor, z: torch.Tensor, cache: Any,
        state: torch.Tensor, inplace_state: bool, adjacent: bool, **kwargs: Any,
    ) -> torch.Tensor:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import causal_conv1d_forward

        layer = self.reference
        mixed = mixed.transpose(1, 2)
        width = x.shape[-1]
        if self.joined is not None and x.is_contiguous() and (width & (width - 1)) == 0:
            g, beta = decode_gates(x, layer.in_proj_a.weight, layer.in_proj_b.weight, layer.dt_bias, layer.A_log)
        else:
            beta = layer.in_proj_b(x).sigmoid()
            a = layer.in_proj_a(x)
            g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
        conv = cache.get_conv_state(layer.layer_idx) if self.fused_convolution else None
        if conv is not None and conv.shape[-1] == 4 and layer.conv1d.bias is None and layer.activation == "silu":
            cache.increase_count(layer.layer_idx, 0)
            mixed = decode_convolution(mixed, conv, layer.conv1d.weight)
        else:
            mixed = causal_conv1d_forward(layer.conv1d, mixed, cache, layer.layer_idx, activation=layer.activation, **kwargs)
        q, k, v = mixed.transpose(1, 2).split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
        attended, fresh = recurrent_step(
            q.view(1, 1, -1, 128), k.view(1, 1, -1, 128), v.view(1, 1, -1, 128), g, beta, state,
            inplace=inplace_state, adjacent=adjacent,
        )
        cache.update_recurrent_state(fresh, layer.layer_idx)
        attended, z = attended.reshape(-1, 128), z.reshape(-1, 128)
        norm = layer.norm
        if (self.fused_output_norm and norm.activation in ("sigmoid", "silu") and norm.weight.shape == (128,)
                and norm.weight.dtype == z.dtype == torch.bfloat16 and norm.weight.is_contiguous()
                and z.is_contiguous() and attended.is_contiguous()):
            normalized = decode_output_norm(
                attended, z, norm.weight, norm.variance_epsilon, sigmoid=norm.activation == "sigmoid",
            )
        else:
            normalized = norm(attended, z)
        return normalized.reshape(1, 1, -1)

    def _prefill(
        self, hidden: torch.Tensor, cache: Any, state: torch.Tensor | None, **kwargs: Any,
    ) -> torch.Tensor:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import causal_conv1d_forward

        from .qwen4_gdn_prefill import conv_channels_first, gated_prefill_norm, packed_reference_prefill

        layer = self.reference
        length = hidden.shape[1]
        mixed = layer.in_proj_qkv(hidden).transpose(1, 2)
        z = layer.in_proj_z(hidden)
        beta = layer.in_proj_b(hidden).sigmoid()
        g = -layer.A_log.float().exp() * F.softplus(layer.in_proj_a(hidden).float() + layer.dt_bias)
        conv = layer.conv1d
        optimize = (self.prefill_scan_graph is not None and self.prefill_scan_graph.optimize
                    and 64 <= length <= 2048
                    and (layer.key_dim, layer.value_dim) == (2048, 4096))
        if optimize:
            mixed = conv_channels_first(mixed)
        mixed = causal_conv1d_forward(conv, mixed, cache, layer.layer_idx, activation=layer.activation, **kwargs)
        mixed = mixed.transpose(1, 2)
        q, k, v = (t.unflatten(-1, (-1, 128)) for t in mixed.split(
            (layer.key_dim, layer.key_dim, layer.value_dim), dim=-1,
        ))
        attended, fresh = packed_reference_prefill(
            q, k, v, g, beta, state, scan_mode=self.prefill_scan_mode, scan_graph=self.prefill_scan_graph,
        )
        cache.update_recurrent_state(fresh, layer.layer_idx)
        attended, z = attended.reshape(-1, 128), z.reshape(-1, 128)
        norm = layer.norm
        if (optimize and norm.activation == "sigmoid" and norm.weight.shape == (128,)
                and norm.weight.dtype == z.dtype == torch.bfloat16 and norm.weight.is_contiguous()
                and z.is_contiguous() and attended.is_contiguous()):
            normalized = gated_prefill_norm(attended, z, norm.weight, norm.variance_epsilon)
        else:
            normalized = norm(attended, z)
        return layer.out_proj(normalized.reshape(1, length, -1))
