"""Single-token BF16 attention over the executor's physical KV blocks."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_split(
    Q, KV, TABLE, PARTIAL, OUTPUT, length, splits, scale2,
    Q_HEAD_STRIDE: tl.constexpr, Q_DIM_STRIDE: tl.constexpr,
    KV_HEADS: tl.constexpr, GROUP: tl.constexpr, CAPACITY: tl.constexpr, PAGE: tl.constexpr,
    TILE: tl.constexpr, SINGLE: tl.constexpr,
):
    # KV: [K or V][KV head][physical page][PAGE tokens][64 channels]
    # CTA (query head, split): [TILE logical tokens] x [64 channels]
    #                 page table --> physical page + slot
    q_head = tl.program_id(0)
    split = tl.program_id(1)
    token = split * TILE + tl.arange(0, TILE)
    channel = tl.arange(0, 64)
    live = token < length
    page = tl.load(TABLE + token // PAGE, mask=live, other=-1)
    live = live & (page >= 0) & (page < CAPACITY)
    kv_head = q_head // GROUP
    index = ((kv_head.to(tl.int64) * CAPACITY + page.to(tl.int64)) * PAGE + token % PAGE) * 64

    query = tl.load(Q + q_head * Q_HEAD_STRIDE + channel * Q_DIM_STRIDE).to(tl.float32)
    key = tl.load(KV + index[:, None] + channel[None, :], live[:, None], 0).to(tl.float32)
    score = tl.sum(key * query[None, :], axis=1) * scale2
    score = tl.where(live, score, -float("inf"))
    maximum = tl.max(score, axis=0)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    probability = tl.exp2(score - shift)
    mass = tl.sum(probability, axis=0)
    value = tl.load(KV + KV_HEADS * CAPACITY * PAGE * 64 + index[:, None] + channel[None, :],
                    live[:, None], 0).to(tl.float32)
    weighted = tl.sum(probability[:, None] * value, axis=0)
    normalized = weighted / tl.where(mass > 0, mass, 1.0)
    if SINGLE:
        tl.store(OUTPUT + q_head * 64 + channel, normalized)
    else:
        row = PARTIAL + (q_head * splits + split) * 65
        tl.store(row + channel, normalized)
        tl.store(row + 64, tl.log2(mass) + shift)


@triton.jit
def _merge_splits(
    PARTIAL, OUTPUT, splits, SPLIT_TILE: tl.constexpr, DIM: tl.constexpr, CHANNELS: tl.constexpr,
    CHANNEL_FIRST: tl.constexpr = False, ROW_EXTRA: tl.constexpr = 1,
):
    # Partial: [query head][split][DIM normalized channels, log2 softmax mass]
    # CTA (query head, channel group): [split tile] x [CHANNELS]
    # Prefill grid [channel group, query head] keeps adjacent CTAs on the
    # same split rows. Only the launch order changes, never the reduction tree.
    head = tl.program_id(1) if CHANNEL_FIRST else tl.program_id(0)
    group = tl.program_id(0) if CHANNEL_FIRST else tl.program_id(1)
    split = tl.arange(0, SPLIT_TILE)
    channel = group * CHANNELS + tl.arange(0, CHANNELS)
    row = PARTIAL + (head * splits + split) * (DIM + ROW_EXTRA)
    mass = tl.load(row + DIM, split < splits, -float("inf"))
    maximum = tl.max(mass, axis=0)
    shift = tl.where(maximum == -float("inf"), 0.0, maximum)
    weights = tl.exp2(mass - shift)
    total = tl.sum(weights, axis=0)
    partial = tl.load(row[:, None] + channel[None, :], split[:, None] < splits, 0.0)
    result = tl.sum(weights[:, None] * partial, axis=0) / tl.where(total > 0, total, 1.0)
    tl.store(OUTPUT + head * DIM + channel, result)


def paged_decode(
    query: torch.Tensor, storage: torch.Tensor, block_table: torch.Tensor, length: int, scale: float,
) -> torch.Tensor:
    """Attend over a validated pool's initialized prefix. Return [1, 1, Q heads, 64]."""
    if (query.ndim != 4 or query.shape[0] != 1 or query.shape[2:] != (1, 64)
            or storage.ndim != 5 or storage.shape[0] != 2 or storage.shape[-1] != 64
            or not storage.is_contiguous() or block_table.ndim != 1 or not block_table.is_contiguous()):
        raise ValueError("expected one query, 64-channel KV pages and a contiguous block table")
    if (query.dtype != torch.bfloat16 or storage.dtype != query.dtype
            or block_table.dtype not in (torch.int32, torch.int64)):
        raise ValueError("paged Decode requires BF16 query/KV and integer page indices")
    heads, kv_heads, capacity, page = query.shape[1], *storage.shape[1:4]
    if (not kv_heads or not heads or heads % kv_heads or not 1 <= length <= min(4096, capacity * page)
            or triton.cdiv(length, page) > block_table.numel() or not math.isfinite(scale) or scale <= 0):
        raise ValueError("invalid GQA layout, attention scale or KV length")
    if not torch.version.hip or not query.is_cuda or storage.device != query.device or block_table.device != query.device:
        raise ValueError("paged Decode requires colocated ROCm tensors")

    tile = 32
    splits = triton.cdiv(length, tile)
    output = torch.empty((1, 1, heads, 64), device=query.device, dtype=query.dtype)
    partial = output if splits == 1 else torch.empty((heads, splits, 65), device=query.device, dtype=torch.float32)
    _decode_split[(heads, splits)](
        query, storage, block_table, partial, output, length, splits, scale * math.log2(math.e),
        query.stride(1), query.stride(3), kv_heads, heads // kv_heads, capacity, page, tile,
        splits == 1, num_warps=4,
    )
    if splits > 1:
        _merge_splits[(heads, 4)](partial, output, splits, triton.next_power_of_2(splits), 64, 16, num_warps=4)
    return output
