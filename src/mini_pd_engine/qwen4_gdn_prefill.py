"""FP32 chunked Gated DeltaNet with paired recurrent matrix products."""

import torch
import triton
from triton import language as tl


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
    *, chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use fused input packing with the reference chunk-rule arithmetic and operation order."""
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
    upper = torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=query.device).triu(1)
    pairwise_decay = cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)
    pairwise_decay = pairwise_decay.masked_fill(upper, float("-inf")).exp()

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
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    for index in range(new_values.shape[2]):
        delta = new_values[:, :, index] - k_cumdecay[:, :, index] @ state
        inter = query[:, :, index] @ state
        core[:, :, index] = inter + intra_chunk_attn[:, :, index] @ delta
        state = state * chunk_decay[:, :, index] + key[:, :, index].transpose(-1, -2) @ delta

    output = core.reshape(batch, heads, padded, value_width)[:, :, :length]
    output = output.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return output, state
