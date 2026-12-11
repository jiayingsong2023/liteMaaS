"""Fused single-token Gated DeltaNet recurrent state update."""

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
import triton
from triton import language as tl


@triton.jit
def _recurrent(
    Q, K, V, G, Beta, State, NewState, Out, GROUP: tl.constexpr, DIM: tl.constexpr, TILE: tl.constexpr,
):
    # State [value head][key row][value column], contiguous value columns.
    # A CTA processes one head and TILE value columns across all key rows.
    head = tl.program_id(0)
    lane_k = tl.arange(0, DIM)
    lane_v = tl.program_id(1) * TILE + tl.arange(0, TILE)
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


def recurrent_step(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    g: torch.Tensor, beta: torch.Tensor, state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads, dim = value.shape[-2:]
    group = heads // key.shape[-2]
    fresh = torch.empty_like(state, memory_format=torch.contiguous_format)
    output = torch.empty_like(value, memory_format=torch.contiguous_format)
    tile = 8
    _recurrent[(heads, dim // tile)](
        query.contiguous(), key.contiguous(), value.contiguous(), g.contiguous(), beta.contiguous(),
        state.contiguous(), fresh, output, group, dim, tile, num_warps=4, enable_fp_fusion=False,
    )
    return output, fresh


class SingleTokenGatedDeltaNet(nn.Module):
    """Use fused recurrence on this model's cached batch-one Decode calls."""

    def __init__(self, reference: nn.Module) -> None:
        super().__init__()
        self.reference = reference

    def forward(
        self, hidden_states: torch.Tensor, cache: Any = None, attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_mask_to_padding_states,
            causal_conv1d_forward,
        )

        layer = self.reference
        if (self.training or torch.is_grad_enabled() or cache is None or hidden_states.shape[:2] != (1, 1)
                or hidden_states.dtype != torch.bfloat16 or not hidden_states.is_cuda
                or layer.head_k_dim != 128 or layer.head_v_dim != 128
                or kwargs.get("cu_seq_lens_q") is not None):
            return layer(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
        state = cache.get_recurrent_state(layer.layer_idx, state_idx=0)
        if state is None or state.dtype != torch.float32 or cache.is_recording_past(layer.layer_idx):
            return layer(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)

        x = apply_mask_to_padding_states(hidden_states, attention_mask)
        mixed = layer.in_proj_qkv(x).transpose(1, 2)
        z = layer.in_proj_z(x)
        beta = layer.in_proj_b(x).sigmoid()
        a = layer.in_proj_a(x)
        g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
        mixed = causal_conv1d_forward(layer.conv1d, mixed, cache, layer.layer_idx, activation=layer.activation, **kwargs)
        q, k, v = mixed.transpose(1, 2).split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
        attended, fresh = recurrent_step(
            q.view(1, 1, -1, 128), k.view(1, 1, -1, 128), v.view(1, 1, -1, 128), g, beta, state,
        )
        cache.update_recurrent_state(fresh, layer.layer_idx)
        return layer.out_proj(layer.norm(attended.reshape(-1, 128), z.reshape(-1, 128)).reshape(1, 1, -1))
