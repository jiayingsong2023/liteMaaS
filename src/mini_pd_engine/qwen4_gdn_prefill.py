"""FP32 chunked Gated DeltaNet with paired recurrent matrix products."""

import torch
import triton
from triton import language as tl


@triton.jit
def _pairwise_decay_masked(
    CumDecay, Pairwise, CHUNKS: tl.constexpr, SIZE: tl.constexpr, BLOCK: tl.constexpr,
):
    # Input [head][chunk][row]; output [head][chunk][row_i][row_j].
    # pid(1) selects head/chunk; pid(0) tiles the flattened row-pair matrix.
    pair = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head_chunk = tl.program_id(1)
    row_i, row_j = pair // SIZE, pair % SIZE
    base = head_chunk * SIZE
    value_i = tl.load(CumDecay + base + row_i, pair < SIZE * SIZE, 0)
    value_j = tl.load(CumDecay + base + row_j, pair < SIZE * SIZE, 0)
    difference = value_i - value_j
    result = tl.where(row_j > row_i, -float("inf"), difference)
    tl.store(Pairwise + head_chunk * SIZE * SIZE + pair, result, pair < SIZE * SIZE)


def pairwise_decay_masked(cum_decay: torch.Tensor) -> torch.Tensor:
    """Match the reference subtraction/mask exactly, writing the result in one kernel."""
    batch, heads, chunks, size = cum_decay.shape
    if batch != 1 or cum_decay.dtype != torch.float32 or not cum_decay.is_contiguous():
        raise ValueError("GDN pairwise decay expects contiguous batch-one FP32 inputs")
    output = torch.empty((batch, heads, chunks, size, size), device=cum_decay.device, dtype=cum_decay.dtype)
    _pairwise_decay_masked[(triton.cdiv(size * size, 256), heads * chunks)](
        cum_decay, output, chunks, size, 256, num_warps=4,
    )
    return output


@triton.jit
def _pack_reference_inputs(
    Query, Key, Value, Beta, Decay, Q, K, V, B, G,
    LENGTH: tl.constexpr, PADDED: tl.constexpr, GROUP: tl.constexpr,
    QTS: tl.constexpr, QHS: tl.constexpr, QDS: tl.constexpr,
    KTS: tl.constexpr, KHS: tl.constexpr, KDS: tl.constexpr,
    VTS: tl.constexpr, VHS: tl.constexpr, VDS: tl.constexpr,
    BTS: tl.constexpr, BHS: tl.constexpr, GTS: tl.constexpr, GHS: tl.constexpr,
    WIDTH: tl.constexpr, BLOCK: tl.constexpr,
):
    # Input: [token][head][channel]; output: [head][padded token][channel].
    # pid(1) selects a head; pid(0) tiles flattened [token][channel] rows.
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.program_id(1)
    token = index // WIDTH
    channel = index % WIDTH
    live = token < LENGTH
    key_head = head // GROUP
    q = tl.load(Query + token * QTS + key_head * QHS + channel * QDS, live, 0).to(tl.float32)
    k = tl.load(Key + token * KTS + key_head * KHS + channel * KDS, live, 0).to(tl.float32)
    v = tl.load(Value + token * VTS + head * VHS + channel * VDS, live, 0).to(tl.float32)
    address = (head * PADDED + token) * WIDTH + channel
    tl.store(Q + address, q, token < PADDED)
    tl.store(K + address, k, token < PADDED)
    tl.store(V + address, v, token < PADDED)
    scalar_live = (index % WIDTH == 0) & (token < PADDED)
    beta = tl.load(Beta + token * BTS + head * BHS, live, 0).to(tl.float32)
    decay = tl.load(Decay + token * GTS + head * GHS, live, 0).to(tl.float32)
    tl.store(B + head * PADDED + token, beta, scalar_live)
    tl.store(G + head * PADDED + token, decay, scalar_live)


def pack_reference_inputs(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    beta: torch.Tensor, decay: torch.Tensor, padded: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse only head expansion, FP32 materialization, and right padding."""
    batch, length, key_heads, key_width = key.shape
    heads, value_width = value.shape[-2:]
    if batch != 1 or heads % key_heads or value_width != key_width or padded < length:
        raise ValueError("incompatible GDN input shapes for packed reference path")
    group = heads // key_heads
    q = torch.empty((batch, heads, padded, key_width), device=query.device, dtype=torch.float32)
    k = torch.empty_like(q)
    v = torch.empty((batch, heads, padded, value_width), device=value.device, dtype=torch.float32)
    b = torch.empty((batch, heads, padded), device=beta.device, dtype=torch.float32)
    g = torch.empty_like(b)
    _pack_reference_inputs[(triton.cdiv(padded * key_width, 256), heads)](
        query, key, value, beta, decay, q, k, v, b, g, length, padded, group,
        *query.stride()[1:], *key.stride()[1:], *value.stride()[1:],
        beta.stride(1), beta.stride(2), decay.stride(1), decay.stride(2),
        key_width, 256, num_warps=4,
    )
    return q, k, v, b, g


def packed_reference_prefill(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    decay: torch.Tensor, beta: torch.Tensor, initial_state: torch.Tensor | None,
    *, chunk_size: int = 64, scan_mode: str = "reference",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use fused input packing with the reference chunk-rule arithmetic and operation order."""
    if scan_mode not in {"reference", "paired-updates"}:
        raise ValueError("unknown GDN Prefill scan mode")
    initial_dtype = query.dtype
    batch, length, heads, value_width = value.shape
    key_width = key.shape[-1]
    padding = (-length) % chunk_size
    padded = length + padding
    query, key, value, beta, decay = pack_reference_inputs(query, key, value, beta, decay, padded)

    # Keep the reference l2 normalization, scaling and padding arithmetic order.
    query = query * torch.rsqrt((query * query).sum(dim=-1, keepdim=True) + 1e-6)
    key = key * torch.rsqrt((key * key).sum(dim=-1, keepdim=True) + 1e-6)
    query = query * (key_width ** -0.5)
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    shape = (batch, heads, -1, chunk_size, key_width)
    query, key, k_beta, v_beta = (x.reshape(shape) for x in (query, key, k_beta, v_beta))
    decay = decay.reshape(batch, heads, -1, chunk_size)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = pairwise_decay_masked(cum_decay).exp()

    ut_system = (k_beta @ key.transpose(-1, -2)) * pairwise_decay
    intra_chunk_attn = (query @ key.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    if initial_state is None:
        state = torch.zeros((batch, heads, key_width, value_width), dtype=new_values.dtype, device=new_values.device)
    else:
        state = initial_state.to(new_values)
    core = torch.zeros_like(new_values)
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    if scan_mode == "paired-updates":
        apply_update = torch.cat((intra_chunk_attn, key.transpose(-1, -2)), dim=-2)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    for index in range(new_values.shape[2]):
        predicted = k_cumdecay[:, :, index] @ state
        inter = query[:, :, index] @ state
        delta = new_values[:, :, index] - predicted
        if scan_mode == "paired-updates":
            local, correction = (apply_update[:, :, index] @ delta).split((chunk_size, key_width), dim=-2)
            core[:, :, index] = inter + local
            state = state * chunk_decay[:, :, index] + correction
        else:
            core[:, :, index] = inter + intra_chunk_attn[:, :, index] @ delta
            state = state * chunk_decay[:, :, index] + key[:, :, index].transpose(-1, -2) @ delta

    output = core.reshape(batch, heads, padded, value_width)[:, :, :length]
    output = output.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return output, state
