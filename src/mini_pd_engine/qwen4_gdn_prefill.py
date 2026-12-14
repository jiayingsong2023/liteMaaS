"""FP32 chunked Gated DeltaNet with paired recurrent matrix products."""

from threading import Lock

import torch
import triton
from triton import language as tl
from triton.language.extra import libdevice

from .qwen4_sparse_graph import _ordered_squares


@triton.jit
def _transpose_conv(X, Y, LENGTH: tl.constexpr, CHANNELS: tl.constexpr):
    # X [token][channel] -> Y [channel][token]. CTA (c,t) covers 128 x 32.
    # Advance channels first so neighboring CTAs reuse the same token rows.
    token = tl.program_id(1) * 32 + tl.arange(0, 32)
    channel = tl.program_id(0) * 128 + tl.arange(0, 128)
    values = tl.load(X + token[:, None] * CHANNELS + channel[None, :], token[:, None] < LENGTH, 0)
    tl.store(Y + channel[:, None] * LENGTH + token[None, :], tl.trans(values), token[None, :] < LENGTH)


def conv_channels_first(mixed: torch.Tensor) -> torch.Tensor:
    """Materialize [1,C,T] before the reference cache append and convolution."""
    batch, channels, length = mixed.shape
    if (batch != 1 or not length or not channels or channels % 128 or not mixed.is_cuda
            or mixed.dtype != torch.bfloat16 or not mixed.transpose(1, 2).is_contiguous()):
        return mixed.contiguous()
    out = mixed.new_empty(mixed.shape)
    # The masked tail uses eight waves to stay below 64 VGPRs per thread.
    _transpose_conv[(channels // 128, triton.cdiv(length, 32))](
        mixed, out, length, channels, num_warps=8 if length % 32 else 4,
    )
    return out


@triton.jit
def _row_squares(X, Out, MEAN: tl.constexpr, EPS: tl.constexpr):
    # One wave per [token,head] row of 128 contiguous channels -> one FP32 scalar.
    row = tl.program_id(0)
    total = _ordered_squares(X, row, 128, 128, 1)
    if MEAN:
        total *= 1.0 / 128.0
    tl.store(Out + row, total + EPS)


def _inverse_norm(x: torch.Tensor, *, mean: bool = False, eps: float = 1e-6) -> torch.Tensor:
    rows = x.numel() // 128
    squares = x.new_empty(rows, dtype=torch.float32)
    _row_squares[(rows,)](x, squares, mean, eps, num_warps=1, enable_fp_fusion=False)
    return torch.rsqrt(squares)


@triton.jit
def _scale_inputs(Q, K, V, Beta, IQ, IK, ScaledQ, UnitK, KB, VB):
    # [head][padded token][128 channels] -> same layout. One CTA handles four rows.
    pos = tl.program_id(0) * 512 + tl.arange(0, 512)
    q = tl.load(Q + pos) * tl.load(IQ + pos // 128)
    k = tl.load(K + pos) * tl.load(IK + pos // 128)
    b = tl.load(Beta + pos // 128)
    v = tl.load(V + pos)
    tl.store(ScaledQ + pos, q * (128.0 ** -0.5))
    tl.store(UnitK + pos, k)
    tl.store(KB + pos, k * b)
    tl.store(VB + pos, v * b)


def _scale_packed(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    scaled, unit, kb, vb = (torch.empty_like(q) for _ in range(4))
    if not q.numel():
        return scaled, unit, kb, vb
    _scale_inputs[(q.numel() // 512,)](
        q, k, v, beta, _inverse_norm(q), _inverse_norm(k), scaled, unit, kb, vb,
        num_warps=4, enable_fp_fusion=False,
    )
    return scaled, unit, kb, vb


@triton.jit
def _apply_gate(X, Z, Weight, Inv, Y):
    # X,Z,Y [token][32 heads][128 channels], Weight [128]. One CTA per four heads.
    pos = tl.program_id(0) * 512 + tl.arange(0, 512)
    x = tl.load(X + pos).to(tl.float32)
    z = tl.load(Z + pos).to(tl.float32)
    w = tl.load(Weight + pos % 128).to(tl.float32)
    scale = tl.load(Inv + pos // 128)
    normalized = (x * scale).to(tl.bfloat16).to(tl.float32)
    weighted = (normalized * w).to(tl.bfloat16).to(tl.float32)
    sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-z))
    tl.store(Y + pos, weighted * sigmoid)


def gated_prefill_norm(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMS normalization and sigmoid gate for contiguous 32-head BF16 Prefill."""
    if (x.shape != z.shape or x.shape[-1] != 128 or x.numel() % 512 or weight.shape != (128,)
            or any(t.dtype != torch.bfloat16 or not t.is_contiguous() or t.device != x.device for t in (x, z, weight))):
        raise ValueError("expected contiguous GDN BF16 inputs with groups of four heads")
    out = torch.empty_like(x)
    if x.numel():
        inv = _inverse_norm(x, mean=True, eps=eps)
        _apply_gate[(x.numel() // 512,)](x, z, weight, inv, out, num_warps=4, enable_fp_fusion=False)
    return out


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


@triton.jit
def _finish_step(State, Decay, Inter, Update, Core, Fresh, HEAD_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    # Per head: Update [64 x 128 local | 128 x 128 correction].
    # CTA (tile,head) writes either Core[head,chunk,:,:] or Fresh[head,:,:].
    tile, head = tl.program_id(0), tl.program_id(1)
    offset = tile * BLOCK + tl.arange(0, BLOCK)
    update = tl.load(Update + head * 24576 + offset)
    if tile < 8192 // BLOCK:
        inter = tl.load(Inter + head * 8192 + offset)
        tl.store(Core + head * HEAD_STRIDE + offset, inter + update)
    else:
        pos = head * 16384 + offset - 8192
        state = tl.load(State + pos)
        decay = tl.load(Decay + head * (HEAD_STRIDE // 8192))
        tl.store(Fresh + pos, state * decay + update)


def scan_prefill_chunks(
    k_cumdecay: torch.Tensor, query: torch.Tensor, new_values: torch.Tensor,
    chunk_decay: torch.Tensor, state: torch.Tensor, core: torch.Tensor,
    apply_update: torch.Tensor | None, *, intra_chunk_attn: torch.Tensor | None = None,
    key: torch.Tensor | None = None, fused_update: bool = False,
) -> torch.Tensor:
    """Evaluate the state-dependent matrix products in chunk order."""
    chunk_size = new_values.shape[-2]
    key_width = state.shape[-2]
    if fused_update and (
        core.shape != (1, 32, 32, 64, 128) or not core.is_contiguous()
        or state.shape != (1, 32, 128, 128) or not state.is_contiguous()
        or chunk_decay.shape != (1, 32, 32, 1, 1) or not chunk_decay.is_contiguous()
        or apply_update is None or apply_update.shape != (1, 32, 32, 192, 64) or query.shape != core.shape
    ):
        raise ValueError("fused GDN scan requires the full 32-head graph layout")
    for index in range(new_values.shape[2]):
        predicted = k_cumdecay[:, :, index] @ state
        inter = query[:, :, index] @ state
        delta = new_values[:, :, index] - predicted
        if fused_update:
            assert apply_update is not None
            update = apply_update[:, :, index] @ delta
            fresh = torch.empty_like(state)
            # Preserve the FP32 multiply followed by a separately rounded add.
            _finish_step[(24576 // 512, 32)](
                state, chunk_decay[:, :, index], inter, update, core[:, :, index], fresh,
                core.stride(1), 512, num_warps=4, enable_fp_fusion=False,
            )
            state = fresh
        elif apply_update is not None:
            local, correction = (apply_update[:, :, index] @ delta).split((chunk_size, key_width), dim=-2)
            core[:, :, index] = inter + local
            state = state * chunk_decay[:, :, index] + correction
        else:
            assert intra_chunk_attn is not None and key is not None
            core[:, :, index] = inter + intra_chunk_attn[:, :, index] @ delta
            state = state * chunk_decay[:, :, index] + key[:, :, index].transpose(-1, -2) @ delta
    return state


class PairedPrefillScanGraph:
    """Share one captured scan between layers with the same layout on one stream."""

    def __init__(self, *, optimize: bool = False) -> None:
        self.optimize = optimize
        self._lock = Lock()
        self._graph: torch.cuda.CUDAGraph | None = None
        self._stream: torch.cuda.Stream | None = None
        self._inputs: tuple[torch.Tensor, ...] = ()
        self._output: tuple[torch.Tensor, torch.Tensor] | None = None
        self.replays = 0

    def _scan(self, inputs: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        k_cumdecay, query, new_values, chunk_decay, state, apply_update = inputs
        fused = (
            self.optimize and new_values.shape == (1, 32, 32, 64, 128)
            and state.shape == (1, 32, 128, 128) and chunk_decay.shape == (1, 32, 32, 1, 1)
            and state.is_contiguous() and chunk_decay.is_contiguous()
        )
        core = torch.empty_like(new_values, memory_format=torch.contiguous_format) if fused else torch.zeros_like(new_values)
        fresh = scan_prefill_chunks(
            k_cumdecay, query, new_values, chunk_decay, state, core, apply_update, fused_update=fused,
        )
        return core, fresh

    def _capture(self, inputs: tuple[torch.Tensor, ...], stream: torch.cuda.Stream) -> None:
        buffers = tuple(torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=t.device) for t in inputs)
        for buffer, source in zip(buffers, inputs):
            buffer.copy_(source)
        capture_stream = torch.cuda.Stream(device=inputs[0].device)
        capture_stream.wait_stream(stream)
        with torch.cuda.stream(capture_stream):
            self._scan(buffers)
        stream.wait_stream(capture_stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=capture_stream):
            output = self._scan(buffers)
        self._stream, self._inputs, self._output, self._graph = stream, buffers, output, graph

    def run_direct(
        self, system: torch.Tensor, values: torch.Tensor, keys: torch.Tensor,
        query: torch.Tensor, decay: torch.Tensor, attention: torch.Tensor, key: torch.Tensor,
        state: torch.Tensor, dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Use the existing graph only for a full chunk on its owning stream."""
        if (self._graph is None or torch.is_grad_enabled() or values.shape != (1, 32, 32, 64, 128)
                or not values.is_cuda):
            return None
        with torch.cuda.device(values.device), self._lock:
            if torch.cuda.is_current_stream_capturing() or torch.cuda.current_stream() != self._stream:
                return None
            k_buf, q_buf, v_buf, decay_buf, state_buf, update_buf = self._inputs
            if (v_buf.shape != values.shape or state_buf.shape != state.shape
                    or v_buf.dtype != values.dtype or state_buf.dtype != state.dtype):
                return None
            # The two solve outputs keep the column-major strides from capture.
            torch.linalg.solve_triangular(system, values, upper=False, unitriangular=True, out=v_buf)
            torch.linalg.solve_triangular(system, keys, upper=False, unitriangular=True, out=k_buf)
            torch.mul(query, decay.exp().unsqueeze(-1), out=q_buf)
            scaled_key = key * (decay[..., -1:] - decay).exp().unsqueeze(-1)
            torch.cat((attention, scaled_key.transpose(-1, -2)), dim=-2, out=update_buf)
            decay_buf.copy_(decay[..., -1].exp()[..., None, None])
            state_buf.copy_(state)
            self._graph.replay()
            self.replays += 1
            assert self._output is not None
            core, fresh = self._output
            # Both results must outlive the next replay, even for FP32 callers.
            output = core.permute(0, 2, 3, 1, 4).to(dtype, copy=True, memory_format=torch.contiguous_format)
            return output.flatten(1, 2), fresh.clone()

    def run(
        self, k_cumdecay: torch.Tensor, query: torch.Tensor, new_values: torch.Tensor,
        chunk_decay: torch.Tensor, state: torch.Tensor, apply_update: torch.Tensor, core: torch.Tensor,
    ) -> torch.Tensor | None:
        # Cache only the common 2,048-token padded scan. Other lengths keep the eager scan.
        if (torch.is_grad_enabled() or not torch.version.hip or not new_values.is_cuda or new_values.ndim != 5
                or new_values.shape[0] != 1 or new_values.shape[1] > 32
                or new_values.shape[-3:] != (32, 64, 128)):
            return None
        inputs = (k_cumdecay, query, new_values, chunk_decay, state, apply_update)
        with torch.cuda.device(new_values.device), self._lock:
            if torch.cuda.is_current_stream_capturing():
                return None
            stream = torch.cuda.current_stream()
            if self._graph is None:
                self._capture(inputs, stream)
            if stream != self._stream or any(
                (source.shape, source.stride(), source.dtype, source.device)
                != (buffer.shape, buffer.stride(), buffer.dtype, buffer.device)
                for source, buffer in zip(inputs, self._inputs)
            ):
                return None
            assert self._graph is not None and self._output is not None
            for buffer, source in zip(self._inputs, inputs):
                buffer.copy_(source)
            self._graph.replay()
            static_core, static_state = self._output
            # The following layer may replay immediately. Give both outputs request-owned storage.
            core.copy_(static_core)
            fresh = static_state.clone()
            self.replays += 1
            return fresh


def packed_reference_prefill(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
    decay: torch.Tensor, beta: torch.Tensor, initial_state: torch.Tensor | None,
    *, chunk_size: int = 64, scan_mode: str = "reference", scan_graph: PairedPrefillScanGraph | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use fused input packing with the reference chunk-rule arithmetic and operation order."""
    if scan_mode not in {"reference", "paired-updates", "paired-updates-graph"}:
        raise ValueError("unknown GDN Prefill scan mode")
    initial_dtype = query.dtype
    batch, length, heads, value_width = value.shape
    key_width = key.shape[-1]
    padding = (-length) % chunk_size
    padded = length + padding
    query, key, value, beta, decay = pack_reference_inputs(query, key, value, beta, decay, padded)

    # Keep the reference l2 normalization, scaling and padding arithmetic order.
    optimize = (scan_mode == "paired-updates-graph" and scan_graph is not None and scan_graph.optimize
                and 64 <= length <= 2048 and (batch, heads, key_width, chunk_size) == (1, 32, 128, 64))
    if optimize:
        query, key, k_beta, v_beta = _scale_packed(query, key, value, beta)
    else:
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

    if initial_state is None:
        state = torch.zeros((batch, heads, key_width, value_width), dtype=v_beta.dtype, device=v_beta.device)
    else:
        state = initial_state.to(v_beta)
    if optimize and length == 2048 and scan_graph is not None:
        result = scan_graph.run_direct(
            ut_system, v_beta, decayed_k_beta, query, cum_decay, intra_chunk_attn, key, state, initial_dtype,
        )
        if result is not None:
            return result
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)
    core = torch.empty_like(new_values) if optimize else torch.zeros_like(new_values)
    query = query * cum_decay.exp().unsqueeze(-1)
    key = key * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    apply_update = (
        torch.cat((intra_chunk_attn, key.transpose(-1, -2)), dim=-2)
        if scan_mode != "reference" else None
    )
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]
    fresh = None
    if scan_mode == "paired-updates-graph" and scan_graph is not None and apply_update is not None:
        fresh = scan_graph.run(k_cumdecay, query, new_values, chunk_decay, state, apply_update, core)
    if fresh is None:
        fresh = scan_prefill_chunks(
            k_cumdecay, query, new_values, chunk_decay, state, core, apply_update,
            intra_chunk_attn=intra_chunk_attn, key=key,
        )

    output = core.reshape(batch, heads, padded, value_width)[:, :, :length]
    output = output.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)
    return output, fresh
