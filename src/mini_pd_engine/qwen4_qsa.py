"""Indexed single-query attention over a Qwen4 grouped KV cache."""

from math import e, log2
from typing import Any

import torch
from torch import nn
import triton
from triton import language as tl

from .paged_attention import _merge_splits


@triton.jit(do_not_specialize=["length", "selected", "splits", "key_head_stride", "value_head_stride"])
def _indexed_split(
    Q, K, V, Indices, Position, Partial, Output, length, selected, splits, scale2,
    QH: tl.constexpr, QD: tl.constexpr, key_head_stride, KT: tl.constexpr, KD: tl.constexpr,
    value_head_stride, VT: tl.constexpr, VD: tl.constexpr, GROUP: tl.constexpr,
    DIM: tl.constexpr, TILE: tl.constexpr, INDEXED: tl.constexpr, SINGLE: tl.constexpr,
    STATIC_KV: tl.constexpr,
):
    # K/V [KV head][physical token][channel]. A CTA handles one query head
    # and a tile of logical tokens, mapped to physical slots through Indices.
    head = tl.program_id(0)
    split = tl.program_id(1)
    logical = split * TILE + tl.arange(0, TILE)
    dim = tl.arange(0, DIM)
    if INDEXED:
        physical = tl.load(Indices + logical, logical < selected, -1)
    else:
        physical = logical
    if STATIC_KV:
        length = tl.load(Position).to(tl.int32) + 1
    live = (logical < selected) & (physical >= 0) & (physical < length)
    kv_head = head // GROUP

    q = tl.load(Q + head * QH + dim * QD).to(tl.float32)
    k = tl.load(K + kv_head * key_head_stride + physical[:, None] * KT + dim[None, :] * KD, live[:, None], 0)
    logits = tl.sum(k.to(tl.float32) * q[None, :], axis=1) * scale2
    logits = tl.where(live, logits, -float("inf"))
    maximum = tl.max(logits, axis=0)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    probability = tl.exp2(logits - shift)
    mass = tl.sum(probability, axis=0)
    v = tl.load(V + kv_head * value_head_stride + physical[:, None] * VT + dim[None, :] * VD, live[:, None], 0)
    weighted = tl.sum(probability[:, None] * v.to(tl.float32), axis=0)
    normalized = weighted / tl.where(mass > 0, mass, 1.0)
    if SINGLE:
        tl.store(Output + head * DIM + dim, normalized)
    else:
        row = Partial + (head * splits + split) * (DIM + 1)
        tl.store(row + dim, normalized)
        tl.store(row + DIM, tl.log2(mass) + shift)


def indexed_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor | None, scale: float,
    *, position: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read a unique set of physical rows, ignoring out-of-bounds padding."""
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (1, 256)
            or key.ndim != 4 or key.shape != value.shape or key.shape[0] != 1 or key.shape[-1] != 256
            or not key.shape[1] or query.shape[1] % key.shape[1]):
        raise ValueError("expected a single QSA query and matching grouped 256-channel KV")
    heads, dim = query.shape[1], query.shape[3]
    length = key.shape[-2]
    selected = length if indices is None else indices.numel()
    output = query.new_empty((1, 1, heads, dim))
    if selected == 0:
        return output.zero_()
    tile = 16
    splits = triton.cdiv(selected, tile)
    partial = output if splits == 1 else torch.empty((heads, splits, dim + 1), device=query.device, dtype=torch.float32)
    _indexed_split[(heads, splits)](
        query, key, value, query if indices is None else indices.contiguous(),
        query if position is None else position, partial, output,
        length, selected, splits, scale * log2(e),
        query.stride(1), query.stride(3), *key.stride()[1:], *value.stride()[1:],
        heads // key.shape[1], dim, tile, indices is not None, splits == 1, position is not None, num_warps=8,
    )
    if splits > 1:
        split_tile = triton.next_power_of_2(splits)
        channels = 8 if split_tile >= 256 else 16
        _merge_splits[(heads, dim // channels)](partial, output, splits, split_tile, dim, channels, num_warps=4)
    return output


def maintain_index_history(
    indexer: nn.Module, hidden: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor, cache: Any, length: int, *, key: torch.Tensor | None = None,
) -> None:
    """Append the raw key and materialize newly completed compression groups."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

    layer = cache.layers[indexer.layer_idx]
    cos, sin = position_embeddings
    if key is None:
        key = indexer.index_qk_proj(hidden)[..., -indexer.index_head_dim:]
    current = torch.cat((key, cos, sin), dim=-1)
    tail = layer.compression_tails["indexer"]
    slot = (length - 1) % indexer.compress_ratio
    tail[:, slot:slot + 1].copy_(current)
    if slot + 1 == indexer.compress_ratio:
        keys, cos_group, sin_group = tail.split((indexer.index_head_dim, cos.shape[-1], sin.shape[-1]), dim=-1)
        pooled = indexer.k_layernorm(keys.float().mean(dim=1, keepdim=True).to(key.dtype))
        pooled = apply_rotary_pos_emb(
            pooled.unsqueeze(2), cos=cos_group[:, :1], sin=sin_group[:, :1], unsqueeze_dim=2,
        ).squeeze(2)
        cache.update_compressed_states(
            pooled, indexer.layer_idx, mask, 1, group_size=indexer.compress_ratio, tail=torch.zeros_like(tail),
        )


def select_unpadded_indices(
    indexer: nn.Module, hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor, cache: Any, length: int,
) -> torch.Tensor:
    """Score completed groups and translate their ranks directly to physical tokens."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

    dim = indexer.index_head_dim
    ratio = indexer.compress_ratio
    count, tail_count = divmod(length, ratio)
    projected = indexer.index_qk_proj(hidden)
    q, k = projected.split((indexer.index_n_heads * dim, dim), dim=-1)
    maintain_index_history(indexer, hidden, rotary, mask, cache, length, key=k)
    q = indexer.q_layernorm(q.view(1, 1, -1, dim))
    q = apply_rotary_pos_emb(q, cos=rotary[0], sin=rotary[1], unsqueeze_dim=2)
    pooled = cache.layers[indexer.layer_idx].compressed_states["indexer"][:, :count]
    scores = torch.matmul(q.float(), pooled.transpose(-1, -2).float().unsqueeze(1))
    scores = scores.relu().sum(dim=-2) / dim ** 0.5
    if tail_count:
        # Keep the reference Top-k input shape, including the invalid unfinished group.
        scores = torch.nn.functional.pad(scores, (0, 1), value=float("-inf"))
    groups = scores.topk(indexer.token_budget // ratio, dim=-1).indices
    offsets = torch.arange(ratio, device=hidden.device)
    selected = (groups[..., None] * ratio + offsets).flatten(-2)
    tail = (offsets[:-1] + count * ratio).masked_fill(offsets[:-1] >= tail_count, -1)
    return torch.cat((selected, tail.view(1, 1, -1)), dim=-1).to(torch.int32)


class SingleTokenQSA(nn.Module):
    """QSA for unpadded greedy decode with Transformers' dynamic compressed cache."""

    def __init__(self, reference: nn.Module, *, direct_index: bool = False) -> None:
        super().__init__()
        self.reference = reference
        self.direct_index = direct_index

    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None, cache: Any = None, *, qsa_unpadded: bool = False,
        qsa_workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None, **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from transformers.cache_utils import DynamicCompressedLayer
        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        layer = self.reference
        if qsa_workspace is None:
            if (not qsa_unpadded or self.training or torch.is_grad_enabled() or cache is None
                    or hidden_states.shape[:2] != (1, 1) or not hidden_states.is_cuda
                    or hidden_states.dtype != torch.bfloat16 or layer.head_dim != 256
                    or attention_mask is None or kwargs.get("output_attentions")
                    or kwargs.get("cu_seq_lens_q") is not None):
                return layer(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
            cached = cache.layers[layer.layer_idx]
            if (type(cached) is not DynamicCompressedLayer or cache.offloading or cached.record_past
                    or not cached.is_initialized or "indexer" not in cached.compression_tails):
                return layer(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)

        shape = (1, 1, -1, layer.head_dim)
        q, gate = layer.q_proj(hidden_states).reshape(1, 1, -1, 2 * layer.head_dim).chunk(2, dim=-1)
        q = layer.q_norm(q).transpose(1, 2)
        k = layer.k_norm(layer.k_proj(hidden_states).view(shape)).transpose(1, 2)
        v = layer.v_proj(hidden_states).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *position_embeddings)
        if qsa_workspace is not None:
            keys, values, position = qsa_workspace
            keys.index_copy_(2, position, k)
            values.index_copy_(2, position, v)
            output = indexed_attention(q, keys, values, None, layer.scaling, position=position)
            return layer.o_proj(output.flatten(2) * gate.reshape(1, 1, -1).sigmoid()), None
        k, v = cache.update(k, v, layer.layer_idx, kwargs=kwargs)

        count = k.shape[-2]
        indexer = layer.indexer
        if count // indexer.compress_ratio <= indexer.token_budget // indexer.compress_ratio:
            maintain_index_history(indexer, hidden_states, position_embeddings, attention_mask, cache, count)
            selection = None
        elif self.direct_index:
            selection = select_unpadded_indices(indexer, hidden_states, position_embeddings, attention_mask, cache, count)
        else:
            selection = indexer(
                hidden_states=hidden_states, position_embeddings=position_embeddings,
                attention_mask=attention_mask, cache=cache, **kwargs,
            )
        output = indexed_attention(q, k, v, selection, layer.scaling)
        return layer.o_proj(output.flatten(2) * gate.reshape(1, 1, -1).sigmoid()), None
