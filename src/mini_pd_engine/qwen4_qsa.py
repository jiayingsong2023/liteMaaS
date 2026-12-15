"""Indexed single-query attention over a Qwen4 grouped KV cache."""

from math import e, log2
from typing import Any

import torch
from torch import nn
import triton
from triton import language as tl

from .paged_attention import _merge_splits


@triton.jit
def _page_rows(Table, tokens, live, capacity, PAGES: tl.constexpr, BLOCK: tl.constexpr):
    # Logical row [block | offset] -> table[block] -> physical [page | offset].
    # Mask both address spaces, including the -1 padding in the selected set.
    block = tokens // BLOCK
    live = live & (block >= 0) & (block < PAGES)
    page = tl.load(Table + block, live, -1)
    live = live & (page >= 0) & (page < capacity // BLOCK)
    return tl.where(live, page * BLOCK + tokens % BLOCK, 0), live


def _page_count(
    table: torch.Tensor | None, block: int, key: torch.Tensor, length: int | None,
) -> tuple[int, int]:
    if table is None:
        return 0, key.shape[2]
    if length is None:
        raise ValueError("paged QSA needs a logical length or Graph capacity")
    if (table.ndim != 1 or not table.is_contiguous() or not table.numel()
            or table.device != key.device or table.dtype != torch.int32
            or block < 1 or block & (block - 1) or key.shape[2] % block
            or not 0 <= length <= table.numel() * block
            or key.shape[2] * key.stride(2) >= 2**31):
        raise ValueError("invalid QSA page layout")
    return table.numel(), length


@triton.jit(do_not_specialize=["length", "selected", "splits", "key_head_stride", "value_head_stride"])
def _indexed_split(
    Q, K, V, Indices, Position, Partial, Output, length, selected, splits, scale2,
    Table, capacity, PAGES: tl.constexpr, BLOCK: tl.constexpr,
    QH: tl.constexpr, QD: tl.constexpr, key_head_stride, KT: tl.constexpr, KD: tl.constexpr,
    value_head_stride, VT: tl.constexpr, VD: tl.constexpr, GROUP: tl.constexpr,
    DIM: tl.constexpr, TILE: tl.constexpr, INDEXED: tl.constexpr, SINGLE: tl.constexpr,
    STATIC_KV: tl.constexpr, BATCH_HEADS: tl.constexpr,
):
    # K/V [KV head][physical token][channel]. A CTA handles one query head
    # and a tile of logical tokens, mapped to physical slots through Indices.
    head = tl.program_id(0)
    # Flatten [request][head] for split and merge. K/V are one shared arena.
    if BATCH_HEADS:
        request = head // BATCH_HEADS
        Table += request * PAGES
        Position += request
        Indices += request * selected
    split = tl.program_id(1)
    logical = split * TILE + tl.arange(0, TILE)
    dim = tl.arange(0, DIM)
    if INDEXED:
        physical = tl.load(Indices + logical, logical < selected, -1)
    else:
        physical = logical
    if STATIC_KV:
        length = tl.minimum(length, tl.load(Position).to(tl.int32) + 1)
    live = (logical < selected) & (physical >= 0) & (physical < length)
    if PAGES:
        physical, live = _page_rows(Table, physical, live, capacity, PAGES, BLOCK)
    kv_head = (head % BATCH_HEADS if BATCH_HEADS else head) // GROUP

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
    *, position: torch.Tensor | None = None, page_table: torch.Tensor | None = None,
    page_size: int = 16, logical_length: int | None = None,
) -> torch.Tensor:
    """Read logical token indices from a contiguous or paged KV cache."""
    if (query.ndim != 4 or not query.shape[0] or not query.shape[1] or query.shape[2:] != (1, 256)
            or key.ndim != 4 or key.shape != value.shape or key.shape[0] != 1 or key.shape[-1] != 256
            or not key.shape[1] or query.shape[1] % key.shape[1]
            or key.device != query.device or value.device != query.device
            or any(t is not None and (t.device != query.device or t.dtype not in (torch.int32, torch.int64))
                   for t in (indices, position))
            or (position is not None and position.numel() != query.size(0))):
        raise ValueError("expected one QSA query per row and matching grouped 256-channel KV")
    batch = query.shape[0]
    if batch > 1:
        if (page_table is None or page_table.ndim != 2 or page_table.shape[0] != batch
                or not page_table.is_contiguous() or position is None or not position.is_contiguous()
                or indices is None or indices.ndim < 2 or indices.shape[0] != batch):
            raise ValueError("batched QSA requires per-request tables, positions and indices")
        query = query.contiguous()
    heads, dim = query.shape[1], query.shape[3]
    pages, length = _page_count(page_table[0] if batch > 1 else page_table, page_size, key, logical_length)
    selected = length if indices is None else indices.numel() // batch
    output = query.new_empty((batch, 1, heads, dim))
    if selected == 0:
        return output.zero_()
    tile = 16
    splits = triton.cdiv(selected, tile)
    total = batch * heads
    partial = output if splits == 1 else torch.empty((total, splits, dim + 1), device=query.device, dtype=torch.float32)
    _indexed_split[(total, splits)](
        query, key, value, query if indices is None else indices.contiguous(),
        query if position is None else position, partial, output,
        length, selected, splits, scale * log2(e),
        page_table, key.shape[-2], pages, page_size,
        dim if batch > 1 else query.stride(1), query.stride(3), *key.stride()[1:], *value.stride()[1:],
        heads // key.shape[1], dim, tile, indices is not None, splits == 1, position is not None,
        heads if batch > 1 else 0, num_warps=8,
    )
    if splits > 1:
        split_tile = triton.next_power_of_2(splits)
        channels = 8 if split_tile >= 256 else 16
        _merge_splits[(total, dim // channels)](partial, output, splits, split_tile, dim, channels, num_warps=4)
    return output


@triton.jit(do_not_specialize=["LENGTH", "qhs", "khs", "vhs"])
def _prefill_indexed_split(
    Q, K, V, Indices, Partial, LENGTH, qhs, khs, vhs,
    Table, capacity, PAGES: tl.constexpr, BLOCK: tl.constexpr,
    QTS: tl.constexpr, KTS: tl.constexpr, VTS: tl.constexpr,
    HEADS: tl.constexpr, GROUP: tl.constexpr, KV_HEADS: tl.constexpr, DIM: tl.constexpr,
    SELECTED: tl.constexpr, SPLITS: tl.constexpr, TILE: tl.constexpr, SCALE2: tl.constexpr,
    VECTOR: tl.constexpr, STEP: tl.constexpr, ROW_EXTRA: tl.constexpr,
):
    # CTA [heads sharing one KV head][one tile of the query's selected KV rows].
    # Q [head][query][channel], K/V [KV head][physical token][channel].
    # Vector grid [query, split, KV head] keeps neighboring CTAs on the same K/V.
    # Head strides in 16-element units expose alignment without specializing on length.
    if VECTOR:
        query = tl.program_id(0)
        kv_head = tl.program_id(2)
        qhs, khs, vhs = qhs * 16, khs * 16, vhs * 16
    else:
        query = tl.program_id(0) // KV_HEADS
        kv_head = tl.program_id(0) % KV_HEADS
    split = tl.program_id(1)
    lanes = tl.arange(0, 16)
    head = kv_head * GROUP + lanes
    channel = tl.arange(0, STEP)
    logical = split * TILE + tl.arange(0, TILE)
    physical = tl.load(Indices + query * SELECTED + logical, logical < SELECTED, -1)
    live = (physical >= 0) & (physical < LENGTH)
    if PAGES:
        physical, live = _page_rows(Table, physical, live, capacity, PAGES, BLOCK)
    score = tl.full((16, TILE), 0.0, tl.float32)
    for start in tl.range(0, DIM, STEP, loop_unroll_factor=1):
        dim = start + channel
        q = tl.load(Q + head[:, None] * qhs + query * QTS + dim[None, :], lanes[:, None] < GROUP, 0)
        k = tl.load(K + kv_head * khs + physical[:, None] * KTS + dim[None, :], live[:, None], 0)
        score = tl.dot(q, tl.trans(k), score)
    score *= SCALE2
    score = tl.where(live[None, :], score, -float("inf"))
    peak = tl.max(score, 1)
    shift = tl.where(peak == -float("inf"), 0.0, peak)
    probs = tl.exp2(score - shift[:, None])
    mass = tl.sum(probs, 1)
    high = probs.to(tl.bfloat16)
    low = (probs - high.to(tl.float32)).to(tl.bfloat16)
    denom = tl.where(mass > 0, mass, 1.0)
    row = ((query * HEADS + head) * SPLITS + split) * (DIM + ROW_EXTRA)
    for start in tl.range(0, DIM, STEP, loop_unroll_factor=1):
        dim = start + channel
        v = tl.load(V + kv_head * vhs + physical[:, None] * VTS + dim[None, :], live[:, None], 0)
        value = tl.dot(low, v, tl.dot(high, v)) / denom[:, None]
        tl.store(Partial + row[:, None] + dim[None, :], value, lanes[:, None] < GROUP)
    tl.store(Partial + row + DIM, tl.log2(mass) + shift, lanes < GROUP)


def indexed_prefill_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor, scale: float,
    *, tile: int = 64, channel_first: bool = True, split_channels: int = 64,
    page_table: torch.Tensor | None = None, page_size: int = 16, logical_length: int | None = None,
) -> torch.Tensor:
    """Read selected KV rows. Use 32 channels for the original kernel, 16 for lower register use."""
    _, heads, length, width = query.shape
    pages, prefix = _page_count(page_table, page_size, key, logical_length)
    kv_heads = key.shape[1]
    selected = indices.shape[-1]
    if (not length or not kv_heads or heads % kv_heads or heads // kv_heads > 16 or width != 256
            or any(t.device != query.device for t in (key, value, indices))
            or indices.shape != (1, length, selected) or not selected or indices.dtype not in (torch.int32, torch.int64)
            or any(t.shape[0] != 1 or t.stride(-1) != 1 or t.dtype != torch.bfloat16 for t in (query, key, value))
            or key.shape != value.shape or key.shape[-1] != width or tile not in (16, 64)):
        raise ValueError("expected batch-one BF16 grouped QSA prefill with logical KV indices")
    if split_channels not in (16, 32, 64):
        raise ValueError("QSA split channels must be 16, 32 or 64")
    splits = triton.cdiv(selected, tile)
    vector = (
        split_channels != 32 and channel_first and tile == 64 and selected == 2051
        and heads == 16 and kv_heads == 2 and prefix <= 32768
        and indices.dtype == torch.int32
        and all(t.stride(1) % 16 == t.stride(2) % 16 == 0 and t.storage_offset() % 8 == 0
                for t in (query, key, value))
    )
    # Partial [query][head][split][256 floats | log2 mass | 3 optional pad floats].
    # 64 channels / 4 floats per lane keeps the same 16 lanes along channels
    # as the original scalar merge. This preserves the split reduction tree.
    extra = 4 if vector else 1
    unit = 16 if vector else 1
    row_elements = heads * splits * (width + extra)
    query_tile = min(length, 512 if vector else 2048, (2**31 - 1) // row_elements)
    if query_tile == 0:
        raise ValueError("QSA Prefill split workspace exceeds the supported offset range")
    partial = torch.empty((query_tile, heads, splits, width + extra), device=query.device, dtype=torch.float32)
    output = query.new_empty((1, length, heads, width))
    channels = 64 if vector else 16
    for start in range(0, length, query_tile):
        end = min(start + query_tile, length)
        queries = end - start
        split_grid = (queries, splits, kv_heads) if vector else (queries * kv_heads, splits)
        _prefill_indexed_split[split_grid](
            query[:, :, start:end], key, value, indices[:, start:end].contiguous(), partial, prefix,
            query.stride(1) // unit, key.stride(1) // unit, value.stride(1) // unit,
            page_table, key.shape[2], pages, page_size,
            query.stride(2), key.stride(2), value.stride(2), heads, heads // kv_heads, kv_heads,
            width, selected, splits, tile, scale * log2(e), vector, split_channels if vector else 32, extra,
            num_warps=8 if tile == 16 else 4, num_stages=1 if vector else 2,
        )
        # The secondary grid dimension is limited to 65535 on some devices.
        contiguous = channel_first and queries * heads <= 65535
        grid = (width // channels, queries * heads) if contiguous else (queries * heads, width // channels)
        _merge_splits[grid](
            partial, output[:, start:end], splits, triton.next_power_of_2(splits), width, channels, contiguous, extra,
            num_warps=4,
        )
    return output


def _prefill_index_scores(query: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
    """Share one FP32 key matrix across all queries of a batch-one Prefill."""
    # [1,T,H,D] -> [T*H,D] @ [D,groups] -> [1,T,H,groups].
    # Keep the original head reduction and the full width (including the tail)
    # so tied Top-k candidates see the same scores in the same positions.
    scores = torch.mm(query.flatten(0, 2).float(), pooled[0].float().T)
    return scores.view(*query.shape[:3], pooled.shape[1]).relu().sum(dim=-2) / query.shape[-1] ** 0.5


def prefill_indices(
    indexer: nn.Module, hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor, cache: Any, **kwargs: Any,
) -> torch.Tensor:
    """Score one unpadded sequence using the reference compression and selection rules."""
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        apply_rotary_pos_emb, prepare_compression_groups, select_compression_indices,
    )

    length = hidden.shape[1]
    dim, ratio = indexer.index_head_dim, indexer.compress_ratio
    cos, sin = rotary
    rope = cos.shape[-1]
    q, k = indexer.index_qk_proj(hidden).split((indexer.index_n_heads * dim, dim), dim=-1)
    q = indexer.q_layernorm(q.reshape(1, length, -1, dim))
    q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
    states = torch.cat((k, cos.expand(1, -1, -1), sin.expand(1, -1, -1)), dim=-1)
    groups, tail = prepare_compression_groups(
        states, mask, group_size=ratio, tail=cache.get_compression_tail(indexer.layer_idx), **kwargs,
    )
    keys, cos_group, sin_group = groups.split((dim, rope, rope), dim=-1)
    pooled = indexer.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
    pooled = apply_rotary_pos_emb(
        pooled.unsqueeze(2), cos=cos_group[:, :, 0], sin=sin_group[:, :, 0], unsqueeze_dim=2,
    ).squeeze(2)
    pooled = cache.update_compressed_states(
        pooled, indexer.layer_idx, mask, length, group_size=ratio, tail=tail, groups=groups,
    )
    scores = _prefill_index_scores(q, pooled)
    return select_compression_indices(scores, mask, indexer.token_budget, group_size=ratio, **kwargs)


def maintain_index_history(
    indexer: nn.Module, hidden: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor, cache: Any, length: int, *, key: torch.Tensor | None = None,
) -> None:
    """Append the raw key and materialize newly completed compression groups."""
    layer = cache.layers[indexer.layer_idx]
    cos, sin = position_embeddings
    if key is None:
        key = indexer.index_qk_proj(hidden)[..., -indexer.index_head_dim:]
    current = torch.cat((key, cos, sin), dim=-1)
    tail = layer.compression_tails["indexer"]
    slot = (length - 1) % indexer.compress_ratio
    tail[:, slot:slot + 1].copy_(current)
    if slot + 1 == indexer.compress_ratio:
        pooled = pool_index_group(indexer, tail, cos.shape[-1])
        cache.update_compressed_states(
            pooled, indexer.layer_idx, mask, 1, group_size=indexer.compress_ratio, tail=torch.zeros_like(tail),
        )


def pool_index_group(indexer: nn.Module, tail: torch.Tensor, rotary_width: int) -> torch.Tensor:
    from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

    keys, cos_group, sin_group = tail.split((indexer.index_head_dim, rotary_width, rotary_width), dim=-1)
    pooled = indexer.k_layernorm(keys.float().mean(dim=1, keepdim=True).to(tail.dtype))
    pooled = apply_rotary_pos_emb(
        pooled.unsqueeze(2), cos=cos_group[:, :1], sin=sin_group[:, :1], unsqueeze_dim=2,
    ).squeeze(2)
    return pooled


class QSAIndexWorkspace:
    """Keep FP32 copies of the completed groups in one append-only Decode request."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.layers: dict[int, tuple[torch.Tensor, int]] = {}

    def fp32_prefix(self, layer: int, length: int, ratio: int, pooled: torch.Tensor) -> torch.Tensor:
        count = length // ratio
        saved = self.layers.get(layer)
        if saved is None:
            buffer = pooled.new_empty((1, self.capacity // ratio, pooled.shape[-1]), dtype=torch.float32)
            start = 0
        else:
            buffer, previous_length = saved
            start = previous_length // ratio if previous_length + 1 == length else 0
        if count > start:
            buffer[:, start:count].copy_(pooled[:, start:count])
        self.layers[layer] = buffer, length
        return buffer[:, :count]


def _rank_index_groups(scores: torch.Tensor, dim: int, tail_count: int, groups: int) -> torch.Tensor:
    scores = scores.relu().sum(dim=-2) / dim ** 0.5
    if tail_count:
        # Keep the reference Top-k input shape, including the invalid unfinished group.
        scores = torch.nn.functional.pad(scores, (0, 1), value=float("-inf"))
    return scores.topk(groups, dim=-1).indices


@triton.jit(do_not_specialize=["count", "tail_count"])
def _expand_qsa_indices(Groups, Output, count, tail_count,
                        GROUPS: tl.constexpr, RATIO: tl.constexpr, TILE: tl.constexpr):
    # Output = [rank 0 tokens | ... | rank GROUPS-1 tokens | unfinished group].
    # A CTA maps TILE adjacent output indices; each ranked group supplies RATIO indices.
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    ranked = i < GROUPS * RATIO
    group = tl.load(Groups + i // RATIO, ranked, 0).to(tl.int32)
    tail_offset = i - GROUPS * RATIO
    tail = tl.where(tail_offset < tail_count, count * RATIO + tail_offset, -1)
    tl.store(Output + i, tl.where(ranked, group * RATIO + i % RATIO, tail), i < GROUPS * RATIO + RATIO - 1)


def _expand_index_groups(
    groups: torch.Tensor, ratio: int, count: int, tail_count: int, *, fused: bool = False,
) -> torch.Tensor:
    if fused:
        indices = groups.new_empty((1, 1, groups.numel() * ratio + ratio - 1), dtype=torch.int32)
        _expand_qsa_indices[(triton.cdiv(indices.numel(), 256),)](
            groups, indices, count, tail_count, groups.numel(), ratio, 256, num_warps=4,
        )
        return indices
    offsets = torch.arange(ratio, device=groups.device)
    selected = (groups[..., None] * ratio + offsets).flatten(-2)
    tail = (offsets[:-1] + count * ratio).masked_fill(offsets[:-1] >= tail_count, -1)
    return torch.cat((selected, tail.view(1, 1, -1)), dim=-1).to(torch.int32)


def select_unpadded_indices(
    indexer: nn.Module, hidden: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor],
    mask: torch.Tensor, cache: Any, length: int, *, workspace: QSAIndexWorkspace | None = None,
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
    if workspace is not None:
        pooled = workspace.fp32_prefix(indexer.layer_idx, length, ratio, pooled)
    scores = torch.matmul(q.float(), pooled.transpose(-1, -2).float().unsqueeze(1))
    groups = _rank_index_groups(scores, dim, tail_count, indexer.token_budget // ratio)
    return _expand_index_groups(groups, ratio, count, tail_count, fused=workspace is not None)


class ReservedQSAKV:
    """Retain request-local K/V storage and expose only the visible prefix."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._layers: dict[int, tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = {}

    def append(
        self, index: int, layer: Any, key: torch.Tensor, value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        previous = (layer.keys, layer.values)
        incoming = (key, value)
        length = previous[0].shape[-2]
        end = length + 1
        saved = self._layers.get(index)
        if end > self.capacity or any(
            old.ndim != 4 or old.shape[0] != 1 or old.shape[-2] != length
            or new.shape != (*old.shape[:-2], 1, old.shape[-1])
            or old.device != new.device or old.dtype != new.dtype
            for old, new in zip(previous, incoming, strict=True)
        ):
            self._layers.pop(index, None)
            return None
        if saved is None or any(old is not visible for old, visible in zip(previous, saved[1], strict=True)):
            # A replaced cache layer (for example, after a crop) is seeded from its current prefix.
            keys, values = previous
            buffers = (
                keys.new_empty((*keys.shape[:-2], self.capacity, keys.shape[-1])),
                values.new_empty((*values.shape[:-2], self.capacity, values.shape[-1])),
            )
            for buffer, old in zip(buffers, previous, strict=True):
                buffer[..., :length, :].copy_(old)
        else:
            buffers = saved[0]
        for buffer, new in zip(buffers, incoming, strict=True):
            buffer[..., length:end, :].copy_(new)
        visible = (buffers[0][..., :end, :], buffers[1][..., :end, :])
        layer.keys, layer.values = visible
        self._layers[index] = (buffers, visible)
        return visible


class SingleTokenQSA(nn.Module):
    """Indexed QSA for unpadded requests with the dynamic compressed cache."""

    def __init__(
        self, reference: nn.Module, *, direct_index: bool = False, indexed_prefill: bool = False, shared_q8: bool = False,
        optimize_prefill: bool = False,
    ) -> None:
        super().__init__()
        self.reference = reference
        self.direct_index = direct_index
        self.indexed_prefill = indexed_prefill
        # With inherited BLAS, hipBLASLt can accumulate flattened GEMM and
        # broadcast BMM differently. Only the pinned rocBLAS runner opts in.
        self.optimize_prefill = indexed_prefill and optimize_prefill
        self.prefill_split_channels = 64
        self.shared_q8 = shared_q8
        self.joined_kv = None
        if shared_q8:
            from .qwen4_q8 import Q8Projection, join_projections

            q, k, v = reference.q_proj, reference.k_proj, reference.v_proj
            if (all(isinstance(m, Q8Projection) for m in (q, k, v))
                    and q.codes.shape == (8192, 2048) and k.codes.shape == v.codes.shape == (512, 2048)):
                self.joined_kv = join_projections(k, v)

    def forward(
        self, hidden_states: torch.Tensor, position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None, cache: Any = None, *, qsa_unpadded: bool = False,
        qsa_workspace: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        qsa_decode_kv: ReservedQSAKV | None = None, qsa_index_workspace: QSAIndexWorkspace | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from transformers.cache_utils import DynamicCompressedLayer

        layer = self.reference
        length = hidden_states.shape[1]
        prefill = (self.indexed_prefill and length > 1 and hidden_states.shape[0] == 1
                   and layer.num_key_value_groups <= 16)
        if qsa_workspace is None:
            if (not qsa_unpadded or self.training or torch.is_grad_enabled() or cache is None
                    or (not prefill and hidden_states.shape[:2] != (1, 1)) or not hidden_states.is_cuda
                    or hidden_states.dtype != torch.bfloat16 or layer.head_dim != 256
                    or attention_mask is None or kwargs.get("output_attentions")
                    or kwargs.get("cu_seq_lens_q") is not None):
                return layer(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
            cached = cache.layers[layer.layer_idx]
            if (not isinstance(cached, DynamicCompressedLayer) or cache.offloading or cached.record_past
                    or (not prefill and (not cached.is_initialized or "indexer" not in cached.compression_tails))):
                return layer(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)

        from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb

        q, k, v, gate = self.project(hidden_states)
        q, k = apply_rotary_pos_emb(layer.q_norm(q).transpose(1, 2), layer.k_norm(k).transpose(1, 2), *position_embeddings)
        if qsa_workspace is not None:
            keys, values, position = qsa_workspace
            keys.index_copy_(2, position, k)
            values.index_copy_(2, position, v)
            output = indexed_attention(q, keys, values, None, layer.scaling, position=position)
            return layer.o_proj(output.flatten(2) * gate.reshape(1, 1, -1).sigmoid()), None
        reserved = qsa_decode_kv.append(layer.layer_idx, cached, k, v) if qsa_decode_kv is not None and length == 1 else None
        if hasattr(cached, "append_paged"):
            k, v = cached.append_paged(k, v)
            paging = cached.paging()
        else:
            k, v = reserved if reserved is not None else cache.update(k, v, layer.layer_idx, kwargs=kwargs)
            paging = {}
        count = paging.get("logical_length", k.shape[-2])
        if prefill:
            indexer = layer.indexer
            if (self.optimize_prefill and length <= 2048 and count <= 32768
                    and (indexer.index_kv_heads, indexer.index_n_heads, indexer.index_head_dim) == (1, 4, 128)):
                selection = prefill_indices(
                    indexer, hidden_states, position_embeddings, attention_mask, cache, **kwargs,
                )
            else:
                selection = indexer(
                    hidden_states=hidden_states, position_embeddings=position_embeddings,
                    attention_mask=attention_mask, cache=cache, **kwargs,
                )
            output = indexed_prefill_attention(
                q, k, v, selection, layer.scaling, channel_first=self.optimize_prefill,
                split_channels=self.prefill_split_channels, **paging,
            )
            return layer.o_proj(output.flatten(2) * gate.reshape(1, length, -1).sigmoid()), None

        indexer = layer.indexer
        if count // indexer.compress_ratio <= indexer.token_budget // indexer.compress_ratio:
            maintain_index_history(indexer, hidden_states, position_embeddings, attention_mask, cache, count)
            selection = None
        elif self.direct_index:
            selection = select_unpadded_indices(
                indexer, hidden_states, position_embeddings, attention_mask, cache, count, workspace=qsa_index_workspace,
            )
        else:
            selection = indexer(
                hidden_states=hidden_states, position_embeddings=position_embeddings,
                attention_mask=attention_mask, cache=cache, **kwargs,
            )
        output = indexed_attention(q, k, v, selection, layer.scaling, **paging)
        return layer.o_proj(output.flatten(2) * gate.reshape(1, 1, -1).sigmoid()), None

    def project(
        self, hidden_states: torch.Tensor, *, verify: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        layer = self.reference
        length = hidden_states.shape[1]
        shape = (1, length, -1, layer.head_dim)
        if (self.shared_q8 and self.joined_kv is not None and self.joined_kv.integer_activations
                and layer.q_proj.integer_activations and hidden_states.shape == (1, length if verify else 1, 2048)):
            from .qwen4_q8 import qsa_qkv_from_shared_quantization

            q, k, v = qsa_qkv_from_shared_quantization(hidden_states, layer.q_proj, self.joined_kv)
        elif verify:
            q, k, v = (proj(hidden_states, verify=True) for proj in (layer.q_proj, layer.k_proj, layer.v_proj))
        else:
            q, k, v = layer.q_proj(hidden_states), layer.k_proj(hidden_states), layer.v_proj(hidden_states)
        q, gate = q.reshape(1, length, -1, 2 * layer.head_dim).chunk(2, dim=-1)
        return q, k.view(shape), v.view(shape).transpose(1, 2), gate
