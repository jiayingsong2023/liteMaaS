"""FP32 chunked Gated DeltaNet with paired recurrent matrix products."""

import torch
from torch.nn import functional as F
import triton
from triton import language as tl


@triton.jit
def _prefill_conv(
    X, Weight, Y, CHANNELS: tl.constexpr, LENGTH: tl.constexpr, PREFIX: tl.constexpr,
    CS: tl.constexpr, TS: tl.constexpr, CHANNEL_MAJOR: tl.constexpr, BLOCK: tl.constexpr,
):
    # [channel][token] or [token][channel]. One lane owns one output position.
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if CHANNEL_MAJOR:
        channel, token = index // LENGTH, index % LENGTH
    else:
        channel, token = index % CHANNELS, index // CHANNELS
    live = index < CHANNELS * LENGTH
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for tap in tl.static_range(4):
        source = token + PREFIX - (3 - tap)
        x = tl.load(X + channel * CS + source * TS, live & (source >= 0), 0).to(tl.float32)
        w = tl.load(Weight + channel * 4 + tap, live, 0).to(tl.float32)
        acc = tl.fma(x, w, acc)
    rounded = acc.to(Y.dtype.element_ty).to(tl.float32)
    tl.store(Y + index, rounded * tl.sigmoid(rounded), live)


def prefill_convolution(source: torch.Tensor, weight: torch.Tensor, length: int) -> torch.Tensor:
    """Apply causal four-tap convolution to the requested suffix in token-major order."""
    _, channels, total = source.shape
    channel_major = source.stride(2) == 1
    result = source.new_empty((1, channels, length) if channel_major else (1, length, channels))
    _prefill_conv[(triton.cdiv(length * channels, 256),)](
        source, weight, result, channels, length, total - length,
        source.stride(1), source.stride(2), channel_major, 256, num_warps=4,
    )
    return result.transpose(1, 2) if channel_major else result


@triton.jit
def _prepare_qkv(
    Query, Key, Value, Beta, Q, K, KB, VB,
    LENGTH: tl.constexpr, PADDED: tl.constexpr, GROUP: tl.constexpr, HEADS: tl.constexpr,
    QTS: tl.constexpr, QHS: tl.constexpr, QDS: tl.constexpr,
    KTS: tl.constexpr, KHS: tl.constexpr, KDS: tl.constexpr,
    VTS: tl.constexpr, VHS: tl.constexpr, VDS: tl.constexpr, WIDTH: tl.constexpr, TOKENS: tl.constexpr,
):
    # Input [token][key/value head][channel]. Output [value head][padded token][channel].
    token = tl.program_id(0) * TOKENS + tl.arange(0, TOKENS)
    head = tl.program_id(1)
    key_head = head // GROUP
    col = tl.arange(0, WIDTH)
    valid = token[:, None] < LENGTH
    q = tl.load(Query + token[:, None] * QTS + key_head * QHS + col[None, :] * QDS, valid, 0).to(tl.float32)
    k = tl.load(Key + token[:, None] * KTS + key_head * KHS + col[None, :] * KDS, valid, 0).to(tl.float32)
    v = tl.load(Value + token[:, None] * VTS + head * VHS + col[None, :] * VDS, valid, 0).to(tl.float32)
    beta = tl.load(Beta + token * HEADS + head, token < LENGTH, 0).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 1) + 1e-6)[:, None] * (WIDTH ** -0.5)
    k = k * tl.rsqrt(tl.sum(k * k, 1) + 1e-6)[:, None]
    address = (head * PADDED + token[:, None]) * WIDTH + col[None, :]
    live = token[:, None] < PADDED
    tl.store(Q + address, q, live)
    tl.store(K + address, k, live)
    tl.store(KB + address, k * beta[:, None], live)
    tl.store(VB + address, v * beta[:, None], live)


def chunked_prefill(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    decay: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None,
    *,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 outputs and the FP32 state after processing this prompt chunk."""
    batch, length, heads, value_width = value.shape
    key_width = key.shape[-1]
    if batch != 1 or length < 2 or key_width != value_width:
        raise ValueError("GDN Prefill expects one multi-token sequence with matching key and value widths")
    group = heads // key.shape[2]
    padding = (-length) % chunk_size

    padded = length + padding
    shape = (batch, heads, padded // chunk_size, chunk_size, key_width)
    q, k, k_beta, v_beta = (torch.empty(shape, device=query.device, dtype=torch.float32) for _ in range(4))
    _prepare_qkv[(triton.cdiv(padded, 4), heads)](
        query, key, value, beta.contiguous(), q, k, k_beta, v_beta, length, padded, group, heads,
        *query.stride()[1:], *key.stride()[1:], *value.stride()[1:], key_width, 4,
        num_warps=4, enable_fp_fusion=False,
    )
    log_decay = decay.transpose(1, 2).contiguous()
    if padding:
        log_decay = F.pad(log_decay, (0, padding))
    log_decay = log_decay.unflatten(2, (-1, chunk_size))
    prefix = log_decay.cumsum(3)
    exp_prefix = prefix.exp()
    future = torch.ones((chunk_size, chunk_size), device=q.device, dtype=torch.bool).triu(1)
    pair_decay = (prefix.unsqueeze(-1) - prefix.unsqueeze(-2)).masked_fill_(future, -torch.inf).exp_()
    lower = (k_beta @ k.transpose(-1, -2)) * pair_decay
    intra = (q @ k.transpose(-1, -2)) * pair_decay
    u = torch.linalg.solve_triangular(lower, v_beta, upper=False, unitriangular=True)
    w = torch.linalg.solve_triangular(lower, k_beta * exp_prefix.unsqueeze(-1), upper=False, unitriangular=True)

    # [chunk rows for the state prediction | chunk rows for the output read].
    read_state = torch.cat((w, q * exp_prefix.unsqueeze(-1)), dim=-2)
    final_prefix = prefix[..., -1:]
    k_to_end = k * (final_prefix - prefix).exp().unsqueeze(-1)
    # [within-chunk output rows | key rows for the state update].
    apply_update = torch.cat((intra, k_to_end.transpose(-1, -2)), dim=-2)
    decay_to_end = final_prefix.exp()[..., None]

    state = initial_state
    if state is None:
        state = q.new_zeros((batch, heads, key_width, value_width))
    output = torch.empty_like(u)
    for index in range(u.shape[2]):
        predicted, inter = (read_state[:, :, index] @ state).split(chunk_size, dim=-2)
        delta = u[:, :, index] - predicted
        local, correction = (apply_update[:, :, index] @ delta).split((chunk_size, key_width), dim=-2)
        output[:, :, index] = inter + local
        state = state * decay_to_end[:, :, index] + correction
    result = output.flatten(2, 3)[:, :, :length].transpose(1, 2)
    return result.to(query.dtype, memory_format=torch.contiguous_format), state
