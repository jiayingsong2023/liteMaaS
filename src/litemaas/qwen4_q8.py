"""Resident Q8_0 projection weights and single-vector Triton GEMV."""

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F
import triton
from triton import language as tl

from .gguf import TensorInfo
from .qwen4_weights import WeightSpec, restore_gdn_order


@triton.jit
def _gemv(
    Codes, Scales, X, Y, N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr,
):
    # Codes [output row][K signed bytes], scales [output row][K/32 half factors].
    # Grid: one CTA per ROWS outputs. Each tile advances COLS across the K axis.
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, COLS)
    acc = tl.full((ROWS, COLS), 0, tl.float32)
    for start in range(0, K, COLS):
        k = start + cols
        code = tl.load(Codes + rows[:, None] * K + k[None, :], rows[:, None] < N, 0)
        scale = tl.load(Scales + rows[:, None] * (K // 32) + k[None, :] // 32, rows[:, None] < N, 0)
        x = tl.load(X + k).to(tl.float32)
        weight = (code.to(tl.float32) * scale.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        acc = tl.fma(weight, x[None, :], acc)
    tl.store(Y + rows, tl.sum(acc, axis=1), rows < N)


@triton.jit
def _prefill_dequantize(Codes, Scales, Weight, COUNT: tl.constexpr, TILE: tl.constexpr):
    # [row][32 signed quantized values per scale]. Each lane writes one BF16 value.
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    live = col < COUNT
    code = tl.load(Codes + col, live, 0).to(tl.float32)
    scale = tl.load(Scales + col // 32, live, 0).to(tl.float32)
    tl.store(Weight + col, code * scale, live)


def dequantize_prefill_weight(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Materialize the same BF16 weights as the FP32 Torch multiply and cast."""
    weight = torch.empty_like(codes, dtype=torch.bfloat16)
    _prefill_dequantize[(triton.cdiv(codes.numel(), 512),)](
        codes, scales, weight, codes.numel(), 512, num_warps=4,
    )
    return weight


class Q8Projection(nn.Module):
    """Q8_0 with scales and codes stored separately for coalesced reads."""

    def __init__(self, codes: torch.Tensor, scales: torch.Tensor, *, prefill_rows: int = 2048) -> None:
        super().__init__()
        self.prefill_rows = prefill_rows
        self.integer_activations = False
        self.wave_decode = False
        self.group_weight_cache = ""
        self.fused_prefill_dequant = False
        self.register_buffer("codes", codes, persistent=False)
        self.register_buffer("scales", scales, persistent=False)

    def forward(
        self, hidden: torch.Tensor, *, global_cache: bool = False, verify: bool = False,
    ) -> torch.Tensor:
        rows, width = self.codes.shape
        if hidden.ndim == 0 or hidden.shape[-1] != width:
            raise ValueError("Q8 projection input width does not match the weight")
        if verify and not self.integer_activations:
            raise ValueError("verification requires integer Q8 projections")
        if (verify or hidden.numel() == width) and hidden.is_cuda and hidden.dtype == torch.bfloat16:
            result = hidden.new_empty((*hidden.shape[:-1], rows))
            if self.integer_activations:
                from .qwen4_int8 import integer_q8_projection

                integer_q8_projection(
                    hidden.contiguous(), self.codes, self.scales, result,
                    group_weight_cache=".cg" if global_cache else self.group_weight_cache, wave=self.wave_decode,
                )
                return result
            tile_rows, tile_cols = 4, min(256, width)
            _gemv[(triton.cdiv(rows, tile_rows),)](
                self.codes, self.scales, hidden.contiguous(), result, rows, width, tile_rows, tile_cols, num_warps=4,
            )
            return result
        # Limit transient BF16 expansion for multi-token Prefill.
        outputs = []
        for start in range(0, rows, self.prefill_rows):
            end = start + self.prefill_rows
            codes = self.codes[start:end]
            scales = self.scales[start:end]
            if (self.fused_prefill_dequant and hidden.is_cuda and hidden.dtype == torch.bfloat16
                    and codes.is_contiguous() and scales.is_contiguous()):
                matrix = dequantize_prefill_weight(codes, scales)
            else:
                matrix = (codes.unflatten(1, (-1, 32)).float() * scales.float()[..., None]).flatten(1).to(hidden.dtype)
            outputs.append(F.linear(hidden, matrix))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)


def load_q8_projection(
    spec: WeightSpec, info: TensorInfo, read: Callable[[str, int, int], torch.Tensor], device: torch.device,
    *, prefill_rows: int = 2048,
) -> Q8Projection:
    part, = spec.parts
    rows, width = spec.shape
    if (info.type_id != 8 or part.shape != spec.shape or width % 32 or width & (width - 1)
            or spec.operation not in ("identity", "qkv", "v_rows", "v_columns")
            or (spec.operation == "v_columns" and spec.v_width % 32)):
        raise ValueError("unsupported Q8_0 projection layout")
    blocks = width // 32
    codes = torch.empty((rows, blocks, 32), dtype=torch.int8, device=device)
    scales = torch.empty((rows, blocks), dtype=torch.float16, device=device)
    for start in range(0, rows, 2048):
        count = min(2048, rows - start)
        raw = read(part.tensor, part.start + start, count).view(count, blocks, 34)
        scales[start:start + count].copy_(raw[..., :2].contiguous().view(torch.float16).squeeze(-1))
        codes[start:start + count].copy_(raw[..., 2:].view(torch.int8))
    codes = restore_gdn_order(codes, spec, values_per_column=32).flatten(1)
    scales = restore_gdn_order(scales, spec, values_per_column=32)
    return Q8Projection(codes.contiguous(), scales.contiguous(), prefill_rows=prefill_rows)


def join_projections(first: Q8Projection, second: Q8Projection) -> Q8Projection:
    """Combine rows for a joint GEMV while preserving the original projection views."""
    joined = Q8Projection(torch.cat((first.codes, second.codes)), torch.cat((first.scales, second.scales)))
    sizes = (first.codes.shape[0], second.codes.shape[0])
    first.codes, second.codes = joined.codes.split(sizes)
    first.scales, second.scales = joined.scales.split(sizes)
    joined.integer_activations = first.integer_activations
    joined.fused_prefill_dequant = first.fused_prefill_dequant
    return joined


def qsa_qkv_from_shared_quantization(
    hidden: torch.Tensor, query: Q8Projection, key_value: Q8Projection,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Use the same Q8 input for Q and a joint K/V row range."""
    from .qwen4_int8 import integer_q8_projection_from_codes, quantize_q8_projection_input

    codes, scales = quantize_q8_projection_input(hidden.contiguous())
    q = hidden.new_empty((*hidden.shape[:-1], query.codes.shape[0]))
    kv = hidden.new_empty((*hidden.shape[:-1], key_value.codes.shape[0]))
    integer_q8_projection_from_codes(codes, scales, query.codes, query.scales, q, wave=query.wave_decode)
    integer_q8_projection_from_codes(codes, scales, key_value.codes, key_value.scales, kv, wave=key_value.wave_decode)
    k, v = kv.chunk(2, dim=-1)
    return q, k, v


class JoinedSharedExpert(nn.Module):
    """Reuse one Q8_0 projection for gate/up during batch-one Decode."""

    def __init__(self, reference: nn.Module) -> None:
        super().__init__()
        self.reference = reference
        gate = reference.gate_proj
        up = reference.up_proj
        self.joined = join_projections(gate, up)

    def forward(self, x: torch.Tensor, *, verify: bool = False) -> torch.Tensor:
        layer = self.reference
        if (not verify and x.shape != (1, self.joined.codes.shape[1])) or not x.is_cuda or x.dtype != torch.bfloat16:
            return layer(x)
        gate, up = self.joined(x, verify=verify).chunk(2, dim=-1)
        return layer.down_proj(layer.act_fn(gate) * up, verify=verify)
