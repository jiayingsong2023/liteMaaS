"""A text-only Qwen4 GGUF reference path using Torch and the Transformers forward."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import json
from math import prod
import os
from pathlib import Path
import sys
from time import perf_counter_ns
from typing import TYPE_CHECKING, Any, Literal

import torch
from torch import nn
from torch.nn import functional as F

from .gguf import Qwen4GGUF, open_qwen4_gguf
from .gguf_quant import BLOCK_LAYOUTS, decode_blocks
from .qwen4_weights import TensorRows, WeightSpec, materialize_weight, qwen4_weight_plan

if TYPE_CHECKING:
    from .qwen4_graph import SegmentedDecode
    from .qwen4_q8 import Q8Projection


_CONTEXT_LIMIT = 4096
_READ_LIMIT = 8 << 20
Q8Mode = Literal["gdn", "head", "all"]
QSAMode = Literal["indexed", "indexed-q8"]
ResidentRouting = Literal["cpu", "gpu"]
SegmentMode = Literal["eager", "graph"]
ExpertActivation = Literal["bf16", "gate-up", "all"]
GDNScanMode = Literal["reference", "paired-updates", "paired-updates-graph"]
BLASPolicy = Literal["rocblas", "inherit"]


def configure_qwen4_blas(device: torch.device, policy: BLASPolicy = "rocblas") -> BLASPolicy:
    """Set the BLAS policy at startup of a dedicated Qwen4 process."""
    if policy == "inherit" or device.type != "cuda" or not torch.version.hip:
        return "inherit"
    # Set both rocBLAS switches before PyTorch creates a GPU BLAS handle.
    os.environ["ROCBLAS_USE_HIPBLASLT"] = "0"
    os.environ["ROCBLAS_USE_HIPBLASLT_BATCHED"] = "0"
    # PyTorch's cublas enum selects hipBLAS/rocBLAS on a ROCm build.
    torch.backends.cuda.preferred_blas_library("cublas")
    return "rocblas"


class GGUFWeights:
    """Read quantized ranges on demand and bound dense dequantization scratch."""

    def __init__(self, checkpoint: Qwen4GGUF, device: torch.device, dtype: torch.dtype) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.dtype = dtype
        self.packed_bytes_read = 0
        self.prefetch_ple = False

    def read_packed(self, name: str, start: int, count: int) -> torch.Tensor:
        with self.checkpoint.tensor_rows(name, start, count) as data:
            self.packed_bytes_read += len(data)
            return torch.frombuffer(bytearray(data), dtype=torch.uint8).to(self.device)

    def _decode(self, packed: bytearray, type_id: int) -> torch.Tensor:
        self.packed_bytes_read += len(packed)
        return decode_blocks(torch.frombuffer(packed, dtype=torch.uint8).to(self.device), type_id)

    def read(self, name: str, start: int, count: int) -> torch.Tensor:
        tensor = self.checkpoint.tensors[name]
        if (tensor.type_id not in BLOCK_LAYOUTS or not 0 <= start < prod(tensor.dimensions[1:])
                or not 0 < count <= prod(tensor.dimensions[1:]) - start):
            raise ValueError(f"invalid quantized row range for {name}")
        width = tensor.dimensions[0]
        rows_per_read = max(1, _READ_LIMIT // tensor.row_bytes)
        if count <= rows_per_read:
            packed = self.read_packed(name, start, count)
            return decode_blocks(packed, tensor.type_id).view(count, width)
        result = torch.empty((count, width), dtype=torch.float32, device=self.device)
        for offset in range(0, count, rows_per_read):
            width_rows = min(rows_per_read, count - offset)
            result[offset:offset + width_rows].copy_(self.read(name, start + offset, width_rows))
        return result

    def gather(self, name: str, indices: torch.Tensor) -> torch.Tensor:
        tensor = self.checkpoint.tensors[name]
        unique, inverse = indices.flatten().unique(sorted=True, return_inverse=True)
        packed = bytearray()
        rows = unique.tolist()
        if self.prefetch_ple and name == "per_layer_token_embd.weight" and len(rows) > 1:
            self.checkpoint.prefetch_rows(name, rows)
        for row in rows:
            with self.checkpoint.tensor_rows(name, row, 1) as data:
                packed.extend(data)
        vectors = self._decode(packed, tensor.type_id).view(-1, tensor.dimensions[0])
        return vectors[inverse].view(*indices.shape, tensor.dimensions[0]).to(self.dtype)


class DiskEmbedding(nn.Module):
    def __init__(self, weights: GGUFWeights, name: str) -> None:
        super().__init__()
        self.weights = weights
        self.name = name
        self.register_buffer("weight", torch.empty(0, device=weights.device), persistent=False)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        return self.weights.gather(self.name, indices)


def ple_row_ids(
    history: list[int], eos: int, multipliers: tuple[int, ...],
    sizes: tuple[int, ...], offsets: tuple[int, ...],
) -> list[int]:
    """Match the signed int64 PLE hash for one token, including EOS-delimited history."""
    mask = (1 << 64) - 1
    shifted = [history[-1]]
    cut = False
    for position in range(1, len(multipliers)):
        previous = history[-1 - position] if len(history) > position else eos
        cut = cut or previous == eos
        shifted.append(eos if cut else previous)

    per_order = len(sizes) // (len(multipliers) - 1)
    mixed = shifted[0] * multipliers[0] & mask
    ids = []
    for position in range(1, len(multipliers)):
        mixed ^= shifted[position] * multipliers[position] & mask
        signed = mixed - (1 << 64) if mixed >= 1 << 63 else mixed
        start = (position - 1) * per_order
        ids.extend(signed % sizes[i] + offsets[i] for i in range(start, start + per_order))
    return ids


class HostPLEEmbedding(nn.Module):
    """Reuse the host's token history to stage the Qwen4 PLE rows directly."""

    def __init__(
        self, reference: nn.Module, multipliers: tuple[int, ...], sizes: tuple[int, ...], offsets: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.reference = reference
        self.multipliers = multipliers
        self.sizes = sizes
        self.offsets = offsets
        embedding = reference.ngram_embedding
        info = embedding.weights.checkpoint.tensors[embedding.name]
        size = len(sizes) * info.row_bytes
        self._pinned = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self._device_rows = torch.empty(size, dtype=torch.uint8, device=embedding.weights.device)
        self._copy_done = torch.cuda.Event()
        self._copy_pending = False

    def forward(
        self, ids: torch.Tensor, cache: Any, *, ple_history: list[int] | None = None, **kwargs: Any,
    ) -> torch.Tensor:
        if "ple_staged" in kwargs:
            return kwargs["ple_staged"]
        if ple_history is None:
            return self.reference(ids, cache, **kwargs)
        embedding = self.reference.ngram_embedding
        rows = ple_row_ids(ple_history, self.reference.eos_token_id, self.multipliers, self.sizes, self.offsets)
        weights = embedding.weights
        info = weights.checkpoint.tensors[embedding.name]
        data = bytearray()
        for row in rows:
            with weights.checkpoint.tensor_rows(embedding.name, row, 1) as packed:
                data.extend(packed)
        if self._copy_pending and not self._copy_done.query():
            self._copy_done.synchronize()
        self._pinned.copy_(torch.frombuffer(data, dtype=torch.uint8))
        self._device_rows.copy_(self._pinned, non_blocking=True)
        self._copy_done.record(torch.cuda.current_stream(weights.device))
        self._copy_pending = True
        weights.packed_bytes_read += len(data)
        cache.update_conv_state(ids, self.reference.layer_idx, state_idx=2, conv_kernel_size=len(self.multipliers) - 1)
        return decode_blocks(self._device_rows, info.type_id).view(1, 1, -1).to(weights.dtype)


class ExpertCache:
    def __init__(self, limit_bytes: int) -> None:
        if limit_bytes < 0:
            raise ValueError("expert cache budget must be nonnegative")
        self.limit = limit_bytes
        self.entries: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self.bytes = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def size(weights: tuple[torch.Tensor, torch.Tensor]) -> int:
        return sum(t.numel() * t.element_size() for t in weights)

    def get(self, key: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor] | None:
        result = self.entries.get(key)
        if result is None:
            self.misses += 1
        else:
            self.hits += 1
            self.entries.move_to_end(key)
        return result

    def put(self, key: tuple[int, int], weights: tuple[torch.Tensor, torch.Tensor]) -> None:
        size = self.size(weights)
        if size > self.limit:
            return
        while self.bytes + size > self.limit:
            _, evicted = self.entries.popitem(last=False)
            self.bytes -= self.size(evicted)
        self.entries[key] = weights
        self.bytes += size


class PackedExpertCache:
    """Fixed-size Q4_K slots for one caller using a single device stream."""

    def __init__(
        self, weights: GGUFWeights, capacity: int, slot_bytes: int, routes: int,
        *, resident_experts: int = 0, shared_slab: torch.Tensor | None = None,
    ) -> None:
        if capacity < routes:
            raise ValueError("packed expert cache must fit one complete route set")
        self.weights = weights
        self.resident_experts = resident_experts
        shape = (capacity, slot_bytes)
        self.imported = shared_slab is not None
        self._staged_layers: set[int] = set()
        if shared_slab is None:
            self.slab = torch.empty(shape, dtype=torch.uint8, device=weights.device)
        else:
            if (resident_experts <= 0 or capacity % resident_experts or shared_slab.shape != shape
                    or shared_slab.device != weights.device or shared_slab.dtype != torch.uint8
                    or not shared_slab.is_contiguous() or shared_slab.storage_offset() != 0
                    or shared_slab.untyped_storage().nbytes() != shared_slab.numel()):
                raise ValueError("incompatible resident expert slab")
            self.slab = shared_slab
        self.entries: OrderedDict[tuple[int, int], int] = OrderedDict()
        self._unused_slot = 0
        self._free_slots: list[int] = []
        self.hits = 0
        self.misses = 0

    @property
    def bytes(self) -> int:
        return self.slab.numel()

    @property
    def can_export(self) -> bool:
        return not self.imported and len(self._staged_layers) * self.resident_experts == self.slab.shape[0]

    def stage_layer(self, layer: int, parts: tuple[TensorRows, ...]) -> None:
        """Fill consecutive slots from expert-major GGUF projection ranges."""
        if self.imported or layer in self._staged_layers:
            raise RuntimeError("resident expert weights are read-only")
        if not self.resident_experts or not 0 <= layer < self.slab.shape[0] // self.resident_experts:
            raise ValueError("layer outside resident expert slab")
        base = layer * self.resident_experts
        start_byte = 0
        for part in parts:
            rows_per_expert = prod(part.shape[1:-1])
            info = self.weights.checkpoint.tensors[part.tensor]
            size = rows_per_expert * info.row_bytes
            for first in range(0, self.resident_experts, 16):
                count = min(16, self.resident_experts - first)
                source = self.weights.read_packed(
                    part.tensor, part.start + first * rows_per_expert, count * rows_per_expert,
                ).view(count, size)
                self.slab[base + first:base + first + count, start_byte:start_byte + size].copy_(source)
            start_byte += size
        if start_byte != self.slab.shape[1]:
            raise ValueError("resident expert does not match slot size")
        self._staged_layers.add(layer)

    def select(
        self, layer: int, experts: list[int], parts: tuple[TensorRows, ...],
    ) -> torch.Tensor:
        ordered = sorted(enumerate(experts), key=lambda entry: entry[1])
        if self.resident_experts:
            self.hits += len(ordered)
            base = layer * self.resident_experts
            return torch.tensor(
                [[base + expert for _, expert in ordered], [position for position, _ in ordered]],
                dtype=torch.int32, device=self.weights.device,
            )
        keys = [(layer, expert) for _, expert in ordered]
        # Pin this token's hits at the end of the LRU before filling any misses.
        for key in keys:
            if key in self.entries:
                self.entries.move_to_end(key)
                self.hits += 1
        for key in keys:
            if key in self.entries:
                continue
            self.misses += 1
            data = bytearray()
            for part in parts:
                count = prod(part.shape[1:-1])
                start = part.start + key[1] * count
                with self.weights.checkpoint.tensor_rows(part.tensor, start, count) as rows:
                    data.extend(rows)
            if len(data) != self.slab.shape[1]:
                raise ValueError("packed expert does not match slot size")
            if self._free_slots:
                slot = self._free_slots.pop()
            elif self._unused_slot < self.slab.shape[0]:
                slot = self._unused_slot
                self._unused_slot += 1
            else:
                _, slot = self.entries.popitem(last=False)
            try:
                self.slab[slot].copy_(torch.frombuffer(data, dtype=torch.uint8))
            except RuntimeError:
                self._free_slots.append(slot)
                raise
            self.weights.packed_bytes_read += len(data)
            self.entries[key] = slot
        return torch.tensor(
            [[self.entries[key] for key in keys], [position for position, _ in ordered]],
            dtype=torch.int32, device=self.weights.device,
        )


class SingleTokenRouter(nn.Module):
    """Use an on-device vector projection and routing for one unpadded token."""

    def __init__(self, reference: nn.Module) -> None:
        super().__init__()
        self.reference = reference

    def forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from .qwen4_hyper import bf16_hyper_projection
        from .qwen4_q4k import single_token_topk

        layer = self.reference
        width = layer.hidden_dim
        if (self.training or torch.is_grad_enabled() or hidden_states.shape != (1, width)
                or not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16
                or (width & (width - 1)) != 0 or not hidden_states.is_contiguous()
                or not layer.weight.is_contiguous() or layer.weight.dtype != torch.bfloat16
                or layer.weight.shape[0] != 256):
            return layer(hidden_states)
        logits = bf16_hyper_projection(hidden_states, layer.weight)
        values, indices = single_token_topk(logits, layer.top_k, normalize=layer.norm_topk_prob)
        return logits, values, indices


class DiskExperts(nn.Module):
    def __init__(
        self, layer: int, weights: GGUFWeights, cache: ExpertCache, gate_up: WeightSpec, down: WeightSpec,
        packed: PackedExpertCache | None = None, *, device_routing: bool = False,
        activation_bits: ExpertActivation = "bf16", packed_prefill: bool = False, tune_rows: bool = False,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.weights = weights
        self.cache = cache
        self.gate_up = gate_up
        self.down = down
        self.packed = packed
        self.device_routing = device_routing
        self.activation_bits = activation_bits
        self.packed_prefill = packed_prefill
        self.pair_experts = False
        self.grouped_prefill = False
        self.tune_rows = tune_rows

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self.packed is not None and hidden_states.shape[0] == 1:
            from .qwen4_q4k import packed_expert_forward, resident_routing

            if self.device_routing:
                self.packed.hits += top_k_index.numel()
                routing = resident_routing(top_k_index, self.layer * self.packed.resident_experts)
            else:
                routing = self.packed.select(
                    self.layer, top_k_index[0].tolist(), self.gate_up.parts + self.down.parts,
                )
            return packed_expert_forward(
                hidden_states, self.packed.slab, routing, top_k_weights, self.down.shape[-1],
                activation_bits=self.activation_bits, tune_rows=self.tune_rows,
            )
        if (self.packed_prefill and self.packed is not None and hidden_states.shape[0] > 1
                and self.packed.resident_experts > 0 and hidden_states.dtype == torch.bfloat16):
            from .qwen4_prefill import packed_expert_prefill

            self.packed.hits += top_k_index.numel()
            return packed_expert_prefill(
                hidden_states, top_k_index, top_k_weights, self.packed.slab,
                self.layer * self.packed.resident_experts, self.down.shape[-1], pair_experts=self.pair_experts,
                grouped=self.grouped_prefill,
            )
        output = torch.zeros_like(hidden_states)
        for expert in top_k_index.unique().tolist():
            tokens, selected = torch.where(top_k_index == expert)
            key = self.layer, expert
            pair = self.cache.get(key)
            if pair is None:
                pair = (
                    materialize_weight(self.gate_up, self.weights.read, expert=expert).to(hidden_states.dtype),
                    materialize_weight(self.down, self.weights.read, expert=expert).to(hidden_states.dtype),
                )
                self.cache.put(key, pair)
            gate, up = F.linear(hidden_states[tokens], pair[0]).chunk(2, dim=-1)
            value = F.linear(F.silu(gate) * up, pair[1]) * top_k_weights[tokens, selected, None]
            output.index_add_(0, tokens, value.to(output.dtype))
        return output


@dataclass(frozen=True)
class ReferenceModel:
    model: nn.Module
    weights: GGUFWeights
    experts: ExpertCache | PackedExpertCache
    eos: frozenset[int]
    prefill_experts: ExpertCache | None = None
    qsa_decode: QSAMode | None = None
    segments: SegmentedDecode | None = None
    short_segments: SegmentedDecode | None = None
    host_ple: bool = False
    reserve_qsa_kv: bool = False
    optimize_qsa_index: bool = False
    sparse_segments: SegmentedDecode | None = None
    supports_verification: bool = False

    def counters(self) -> dict[str, int]:
        prefill = self.prefill_experts
        return {
            "packed_weight_bytes_read": self.weights.packed_bytes_read,
            "expert_cache_hits": self.experts.hits + (prefill.hits if prefill else 0),
            "expert_cache_misses": self.experts.misses + (prefill.misses if prefill else 0),
        }


def gdn_q8_cache_projections(model: nn.Module) -> list[Q8Projection]:
    """Find the GDN Decode projections that use the tested grouped shapes."""
    from .qwen4_gdn import SingleTokenGatedDeltaNet
    from .qwen4_q8 import Q8Projection

    return [
        projection
        for layer in model.modules() if isinstance(layer, SingleTokenGatedDeltaNet)
        for projection in (layer.joined, layer.reference.out_proj)
        if isinstance(projection, Q8Projection) and projection.integer_activations
        and projection.codes.shape in {(12288, 2048), (2048, 4096)}
    ]


def load_reference(
    checkpoint: Qwen4GGUF, config_file: Path, device: torch.device, expert_mib: int,
    *, compute_dtype: torch.dtype | None = None, packed_decode: bool = False,
    q8_projections: Q8Mode | None = None, fused_gdn: bool = False,
    qsa_decode: QSAMode | None = None, resident_routing: ResidentRouting | None = None,
    q8_shared_experts: bool = False, graph_decode_blocks: bool = False,
    decode_segments: SegmentMode | None = None,
    expert_activation: ExpertActivation = "bf16", fused_hyper_connection: bool = False,
    integer_q8_projections: bool = False, short_qsa_graph: bool = False,
    fused_gdn_conv: bool = False, direct_qsa_index: bool = False,
    joined_quantized_projections: bool = False, host_ple: bool = False, bf16_hyper_gemv: bool = False,
    packed_expert_prefill: bool = False, indexed_qsa_prefill: bool = False,
    fused_gdn_prefill: bool = False, fused_q8_prefill_dequant: bool = False,
    gdn_prefill_scan: GDNScanMode = "reference",
    reserve_qsa_kv: bool = False,
    qsa_shared_q8: bool = False,
    gdn_q8_global_cache: bool = False,
    optimize_qsa_index: bool = False,
    tune_expert_rows: bool = False,
    fuse_gdn_output_norm: bool = False,
    sparse_qsa_capacity: int = 0,
    blas_policy: BLASPolicy = "inherit",
    shared_experts: torch.Tensor | None = None,
    prefetch_ple: bool = False,
) -> ReferenceModel:
    """Load weights. Pass the startup result of configure_qwen4_blas for pinned Prefill."""
    try:
        from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig
        from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding
    except ImportError as error:
        raise RuntimeError("the Qwen4 runner requires a separate Transformers 5.27.0 overlay") from error

    config_data = json.loads(config_file.read_text())
    if config_data.get("model_type") != "qwen4_moe":
        raise ValueError("expected the original Qwen4 configuration")
    cfg = Qwen4MoeTextConfig(**config_data["text_config"])
    plan = qwen4_weight_plan(checkpoint.metadata, checkpoint.tensors)
    with torch.device("meta"):
        model = Qwen4MoeForCausalLM(cfg)
    existing = dict(model.named_parameters())
    ple_weight = next(iter(plan.ple_buffers)).rsplit(".", 1)[0] + ".ngram_embedding.weight"
    if (set(existing) != set(plan.parameters) | {ple_weight}
            or any(existing[name].shape != spec.shape for name, spec in plan.parameters.items())
            or existing[ple_weight].shape != plan.ple_tensor.dimensions[::-1]):
        raise ValueError("Qwen4 config and GGUF parameter layouts disagree")
    dtype = compute_dtype or (torch.bfloat16 if device.type == "cuda" else torch.float32)
    if (q8_projections or qsa_decode or q8_shared_experts or graph_decode_blocks) and (
        device.type != "cuda" or dtype != torch.bfloat16
    ):
        raise ValueError("Q8 projections, QSA Decode and graph blocks require GPU BF16 compute")
    if fused_gdn and (device.type != "cuda" or dtype != torch.bfloat16):
        raise ValueError("fused GDN requires GPU BF16 compute")
    if fused_gdn_conv and not fused_gdn:
        raise ValueError("fused convolution requires fused GDN")
    if fused_gdn_prefill and not fused_gdn:
        raise ValueError("fused GDN Prefill requires fused GDN")
    if gdn_prefill_scan != "reference" and not fused_gdn_prefill:
        raise ValueError("experimental GDN scan modes require fused GDN Prefill")
    if gdn_prefill_scan == "paired-updates-graph" and not torch.version.hip:
        raise ValueError("GDN Prefill scan graph requires ROCm")
    if direct_qsa_index and qsa_decode is None:
        raise ValueError("direct QSA index requires indexed QSA Decode")
    if reserve_qsa_kv and (qsa_decode is None or decode_segments is None):
        raise ValueError("QSA KV reservation requires indexed and segmented Decode")
    if optimize_qsa_index and (not direct_qsa_index or decode_segments is None):
        raise ValueError("QSA index optimization requires direct indexing and segmented Decode")
    if qsa_shared_q8 and (qsa_decode != "indexed-q8" or not integer_q8_projections):
        raise ValueError("shared QSA input quantization requires indexed Q8 Decode and integer Q8 projections")
    if gdn_q8_global_cache and (not fused_gdn or not integer_q8_projections or q8_projections not in ("gdn", "all")):
        raise ValueError("GDN Q8 global cache requires fused GDN and integer Q8 GDN projections")
    if tune_expert_rows and expert_activation == "bf16":
        raise ValueError("expert row tuning requires integer activation projections")
    if fuse_gdn_output_norm and (not fused_gdn or not torch.version.hip or device.type != "cuda"
                                or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1151"):
        raise ValueError("fused GDN output norm requires fused GDN on gfx1151")
    if indexed_qsa_prefill and (qsa_decode is None or not torch.version.hip or device.type != "cuda"
                                or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1151"):
        raise ValueError("indexed QSA Prefill requires indexed QSA Decode on gfx1151")
    if sparse_qsa_capacity and (
        not cfg.indexer_budget + cfg.indexer_compress_ratio <= sparse_qsa_capacity <= cfg.max_position_embeddings
        or decode_segments != "graph" or not direct_qsa_index or not host_ple or not fused_hyper_connection
        or cfg.hidden_size != 2048 or cfg.indexer_head_dim != 128 or cfg.head_dim != 256
        or graph_decode_blocks or not torch.version.hip or device.type != "cuda"
        or torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] != "gfx1151"
    ):
        raise ValueError("sparse QSA graphs require a valid capacity, gfx1151, graph segments, direct QSA, "
                         "host PLE, fused hyper-connection and no nested graph blocks")
    if host_ple and decode_segments is None:
        raise ValueError("host PLE requires the segmented Decode path")
    if short_qsa_graph and (decode_segments != "graph" or qsa_decode is None or cfg.indexer_budget < 128):
        raise ValueError("short QSA graph requires graph Decode segments and indexed QSA with budget ≥128")
    if decode_segments and (resident_routing != "gpu" or not fused_gdn):
        raise ValueError("Decode segments require GPU resident expert routing and fused GDN")
    if packed_expert_prefill and resident_routing != "gpu":
        raise ValueError("packed expert Prefill requires GPU resident expert routing")
    if shared_experts is not None and not resident_routing:
        raise ValueError("shared experts require resident routing")
    weights = GGUFWeights(checkpoint, device, dtype)
    weights.prefetch_ple = prefetch_ple
    budget = expert_mib * 1024**2
    packed_decode = packed_decode or resident_routing is not None
    if expert_activation != "bf16" or integer_q8_projections:
        if device.type != "cuda" or not torch.version.hip or (expert_activation != "bf16" and not packed_decode):
            raise ValueError("Integer activations require ROCm and packed expert weights for MoE")
        architecture = torch.cuda.get_device_properties(device).gcnArchName.split(":")[0]
        if architecture != "gfx1151":
            raise ValueError("Q8 expert activations are verified on gfx1151")
    experts = ExpertCache(0 if packed_decode else budget)
    packed = None
    if packed_decode:
        if device.type != "cuda" or dtype != torch.bfloat16:
            raise ValueError("packed expert decode requires GPU BF16 compute")
        gate = plan.parameters["model.layers.0.mlp.experts.gate_up_proj"]
        down = plan.parameters["model.layers.0.mlp.experts.down_proj"]
        if any(width < 256 or width & (width - 1) for width in (gate.shape[-1], down.shape[-1])):
            raise ValueError("packed expert decode requires power-of-two widths of at least 256")
        routed_parts = tuple(part for name, spec in plan.parameters.items() if ".mlp.experts." in name
                             for part in spec.parts)
        if any(checkpoint.tensors[part.tensor].type_id != 12 for part in routed_parts):
            raise ValueError("packed expert decode requires Q4_K expert tensors")
        slot_bytes = sum(prod(part.shape[1:-1]) * checkpoint.tensors[part.tensor].row_bytes
                       for part in gate.parts + down.parts)
        total = cfg.num_experts * len(model.model.layers)
        capacity = total if resident_routing else min(budget // slot_bytes, total)
        packed = PackedExpertCache(
            weights, capacity, slot_bytes, cfg.num_experts_per_tok,
            resident_experts=cfg.num_experts if resident_routing else 0,
            shared_slab=shared_experts,
        )

    pair_experts = bool(packed_expert_prefill and torch.version.hip and device.type == "cuda"
                        and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx1151")
    for layer, module in enumerate(model.model.layers):
        prefix = f"model.layers.{layer}.mlp.experts."
        gate, down = (plan.parameters[prefix + name] for name in ("gate_up_proj", "down_proj"))
        if packed is not None and resident_routing and shared_experts is None:
            packed.stage_layer(layer, gate.parts + down.parts)
        module.mlp.experts = DiskExperts(
            layer, weights, experts, gate, down, packed, device_routing=resident_routing == "gpu", activation_bits=expert_activation,
            packed_prefill=packed_expert_prefill, tune_rows=tune_expert_rows,
        )
        module.mlp.experts.pair_experts = pair_experts
        module.mlp.experts.grouped_prefill = pair_experts and blas_policy == "rocblas"
    name, _, _ = ple_weight.rpartition(".")
    parent, _, attr = name.rpartition(".")
    setattr(model.get_submodule(parent), attr, DiskEmbedding(weights, plan.ple_tensor.name))

    for qualified, spec in plan.parameters.items():
        if ".mlp.experts." in qualified:
            continue
        parent, _, name = qualified.rpartition(".")
        gdn_q8 = q8_projections in ("gdn", "all") and parent.endswith((
            ".linear_attn.in_proj_qkv", ".linear_attn.in_proj_z", ".linear_attn.out_proj",
        ))
        head_q8 = q8_projections in ("head", "all") and parent == "lm_head"
        qsa_q8 = qsa_decode == "indexed-q8" and parent.endswith((
            ".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj", ".self_attn.o_proj",
        ))
        shared_q8 = q8_shared_experts and parent.endswith((
            ".shared_expert.gate_proj", ".shared_expert.up_proj", ".shared_expert.down_proj",
        ))
        hyper_q8 = (
            joined_quantized_projections and fused_hyper_connection
            and (".attn_hyper_connection." in qualified or ".mlp_hyper_connection." in qualified
                 or ".hyper_connection_mixer." in qualified)
            and spec.operation == "identity" and len(spec.shape) == 2
            and checkpoint.tensors[spec.parts[0].tensor].type_id == 8
        )
        if gdn_q8 or head_q8 or qsa_q8 or shared_q8 or hyper_q8:
            from .qwen4_q8 import load_q8_projection

            container, _, attr = parent.rpartition(".")
            info = checkpoint.tensors[spec.parts[0].tensor]
            # Keep the QSA Prefill GEMM shape identical to the dense reference.
            prefill = {"prefill_rows": spec.shape[0]} if qsa_q8 or shared_q8 or hyper_q8 else {}
            projection = load_q8_projection(spec, info, weights.read_packed, device, **prefill)
            setattr(model.get_submodule(container), attr, projection)
            continue
        tensor = materialize_weight(spec, weights.read)
        parameter_dtype = torch.float32 if name == "A_log" else weights.dtype
        model.get_submodule(parent).register_parameter(
            name, nn.Parameter(tensor.to(parameter_dtype), requires_grad=False),
        )
    if fused_gdn:
        from .qwen4_gdn import SingleTokenGatedDeltaNet
        from .qwen4_gdn_prefill import PairedPrefillScanGraph

        prefill_scan_graph = None
        if gdn_prefill_scan == "paired-updates-graph":
            prefill_scan_graph = PairedPrefillScanGraph(
                optimize=blas_policy == "rocblas" and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx1151",
            )
        for layer in model.model.layers:
            if hasattr(layer, "linear_attn"):
                layer.linear_attn = SingleTokenGatedDeltaNet(
                    layer.linear_attn, fused_convolution=fused_gdn_conv, join_projections=joined_quantized_projections,
                    fused_prefill=fused_gdn_prefill, prefill_scan_mode=gdn_prefill_scan,
                    prefill_scan_graph=prefill_scan_graph, fused_output_norm=fuse_gdn_output_norm,
                )
    if qsa_decode:
        from .qwen4_qsa import SingleTokenQSA

        for layer in model.model.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn = SingleTokenQSA(
                    layer.self_attn, direct_index=direct_qsa_index, indexed_prefill=indexed_qsa_prefill,
                    shared_q8=qsa_shared_q8, optimize_prefill=blas_policy == "rocblas",
                )
    for qualified, values in plan.ple_buffers.items():
        parent, _, name = qualified.rpartition(".")
        setattr(model.get_submodule(parent), name, torch.tensor(values, dtype=torch.long, device=device))
    if host_ple:
        parent = ple_weight.rsplit(".", 2)[0]
        owner, _, name = parent.rpartition(".")
        setattr(model.get_submodule(owner), name, HostPLEEmbedding(
            model.get_submodule(parent),
            plan.ple_buffers[parent + ".layer_multipliers"],
            plan.ple_buffers[parent + ".ngram_heads_vocab_sizes"],
            plan.ple_buffers[parent + ".ngram_heads_offsets"],
        ))
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to(device=device)
    if any(t.device != device for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Qwen4 reference model retains uninitialized tensors")
    model.eval()
    if q8_shared_experts:
        from .qwen4_q8 import JoinedSharedExpert

        for layer in model.model.layers:
            layer.mlp.shared_expert = JoinedSharedExpert(layer.mlp.shared_expert).eval()
    if integer_q8_projections or fused_q8_prefill_dequant:
        from .qwen4_q8 import Q8Projection

        for module in model.modules():
            if isinstance(module, Q8Projection):
                module.integer_activations = integer_q8_projections
                module.fused_prefill_dequant = fused_q8_prefill_dequant
    if gdn_q8_global_cache:
        projections = gdn_q8_cache_projections(model)
        if not projections:
            raise ValueError("no GDN projections support the global-cache hint")
        for projection in projections:
            projection.group_weight_cache = ".cg"
    if fused_hyper_connection:
        from .qwen4_hyper import FusedHyperConnection, HyperPrefillLayer

        prefill_norm = (
            blas_policy == "rocblas" and torch.version.hip is not None and device.type == "cuda"
            and torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx1151"
        )

        def wrap_mixer(module: nn.Module) -> FusedHyperConnection:
            return FusedHyperConnection(module, bf16_gemv=bf16_hyper_gemv, prefill_norm=prefill_norm).eval()

        for layer in model.model.layers:
            layer.attn_hyper_connection = wrap_mixer(layer.attn_hyper_connection)
            layer.mlp_hyper_connection = wrap_mixer(layer.mlp_hyper_connection)
        model.model.hyper_connection_mixer = wrap_mixer(model.model.hyper_connection_mixer)
        if prefill_norm and not graph_decode_blocks and cfg.hc_count == 4 and cfg.hidden_size == 2048:
            for index, layer in enumerate(model.model.layers):
                model.model.layers[index] = HyperPrefillLayer(layer).eval()
    if expert_activation != "bf16":
        for layer in model.model.layers:
            layer.mlp.gate = SingleTokenRouter(layer.mlp.gate).eval()
    segments = None
    short_segments = None
    covered: set[int] = set()
    if decode_segments:
        from .qwen4_graph import SegmentedDecode, recurrent_segments

        assert packed is not None
        spans = recurrent_segments(model.model.layers)
        covered = {index for start, stop in spans.items() for index in range(start, stop)}
        segments = SegmentedDecode(
            model, packed, spans, replay=decode_segments == "graph", fused_residuals=fused_hyper_connection,
        )
    sparse_segments = None
    if sparse_qsa_capacity:
        assert packed is not None
        if integer_q8_projections:
            for projection in model.modules():
                if isinstance(projection, Q8Projection):
                    projection.wave_decode = True
        if any(layer.ple is not None and hasattr(layer, "self_attn") for layer in model.model.layers):
            raise ValueError("sparse QSA graphs require separate PLE and QSA layers")
        sparse_segments = SegmentedDecode(
            model, packed, recurrent_segments(model.model.layers, include_ple=True),
            replay=True, fused_residuals=True, sparse_capacity=sparse_qsa_capacity,
        )
    if short_qsa_graph:
        from .qwen4_graph import ShortQSAWorkspace

        assert packed is not None
        qsa_layers = tuple(i for i, layer in enumerate(model.model.layers) if hasattr(layer, "self_attn"))
        if not qsa_layers or any(model.model.layers[i].ple is not None for i in qsa_layers):
            raise ValueError("short QSA graph requires separate PLE and QSA layers")
        spans = recurrent_segments(model.model.layers, include_qsa=True)
        covered.update(index for start, stop in spans.items() for index in range(start, stop))
        short_segments = SegmentedDecode(
            model, packed, spans, replay=True, short=ShortQSAWorkspace(qsa_layers, capacity=128),
            fused_residuals=fused_hyper_connection,
        )
    if graph_decode_blocks:
        from .qwen4_graph import DecodeBlockGraph

        stream = torch.cuda.Stream(device=device)
        hc_shape = (1, 1, cfg.hidden_size * cfg.hc_count)
        for index, layer in enumerate(model.model.layers):
            if index in covered:
                continue
            layer.attn_hyper_connection = DecodeBlockGraph(layer.attn_hyper_connection, hc_shape, device, stream)
            layer.mlp_hyper_connection = DecodeBlockGraph(layer.mlp_hyper_connection, hc_shape, device, stream)
            layer.mlp.shared_expert = DecodeBlockGraph(layer.mlp.shared_expert, (1, cfg.hidden_size), device, stream)
        model.model.hyper_connection_mixer = DecodeBlockGraph(
            model.model.hyper_connection_mixer, hc_shape, device, stream,
        )
    eos = checkpoint.metadata.get("tokenizer.ggml.eos_token_id")
    if type(eos) is not int or not 0 <= eos < cfg.vocab_size:
        raise ValueError("Qwen4 GGUF has an invalid end-of-generation token")
    return ReferenceModel(
        model.eval(), weights, packed or experts, frozenset({eos}), experts if packed else None,
        qsa_decode, segments, short_segments, host_ple, reserve_qsa_kv, optimize_qsa_index, sparse_segments,
        supports_verification=bool(
            sparse_segments and q8_projections == "all" and qsa_decode == "indexed-q8" and q8_shared_experts
            and integer_q8_projections and joined_quantized_projections and bf16_hyper_gemv and fused_gdn
            and fused_gdn_conv and fuse_gdn_output_norm and resident_routing == "gpu" and expert_activation == "all"
        ),
    )


def prefill_prompt(
    model: ReferenceModel, ids: torch.Tensor, chunk_tokens: int | None,
) -> tuple[torch.Tensor, Any]:
    """Append prompt chunks to one request cache and return the last-token logits."""
    cache = None
    qsa_args = {"qsa_unpadded": True} if model.qsa_decode else {}
    for chunk in ids.split(chunk_tokens or ids.shape[-1], dim=-1):
        result = model.model(input_ids=chunk, cache=cache, use_cache=True, logits_to_keep=1, **qsa_args)
        cache = getattr(result, "cache", None)
        if cache is None:
            cache = result.past_key_values
    return result.logits, cache


def draft_suffix(output: list[int], width: int, *, match: int = 8) -> list[int]:
    """Propose from a previous matching suffix, allowing overlapping periods."""
    if width < 2 or len(output) <= match:
        return []
    suffix = output[-match:]
    for stop in range(len(output) - 1, max(match - 1, len(output) - 257), -1):
        if output[stop - match:stop] == suffix:
            period = output[stop:]
            return [period[i % len(period)] for i in range(width - 1)]
    return []


def _verify_draft(
    segments: SegmentedDecode, cache: Any, device: torch.device, history: list[int], inputs: list[int],
) -> tuple[torch.Tensor, list[int]] | None:
    """Commit a whole greedy block, or rewind to just before its first input."""
    checkpoint = segments.checkpoint()
    block = torch.tensor([inputs], dtype=torch.long, device=device)
    logits = segments.verifier(len(inputs)).step(
        block, cache, len(history), qsa_unpadded=True, ple_history=history + inputs,
    )
    predicted = logits.argmax(dim=-1)
    verified = predicted[0].tolist()
    if verified[:-1] == inputs[1:]:
        history.extend(inputs)
        return predicted[:, -1:], verified
    for state, saved in checkpoint:
        state.copy_(saved)
    return None


@torch.inference_mode()
def generate(
    model: ReferenceModel, tokens: list[int], limit: int, *,
    ignore_eos: bool = False, phase_stats: bool = False,
    replay_ids: list[int] | None = None, context_tokens: int = _CONTEXT_LIMIT,
    prefill_chunk_tokens: int | None = None, verify_tokens: int = 0,
) -> dict[str, object]:
    vocab = model.model.config.vocab_size
    max_context = getattr(model.model.config, "max_position_embeddings", _CONTEXT_LIMIT)
    if not 1 <= context_tokens <= max_context or not tokens or not 1 <= limit or len(tokens) + limit > context_tokens or any(
        not 0 <= token < vocab for token in tokens
    ):
        raise ValueError("invalid prompt IDs or context/output budget")
    if prefill_chunk_tokens is not None and prefill_chunk_tokens < 1:
        raise ValueError("Prefill chunk must be positive")
    if replay_ids is not None and (not ignore_eos or len(replay_ids) != limit - 1
                                   or any(not 0 <= token < vocab for token in replay_ids)):
        raise ValueError("replay requires one valid input ID per Decode step and ignores EOS")
    device = model.weights.device
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    replay = (torch.tensor(replay_ids, dtype=torch.long, device=device).view(-1, 1, 1)
              if replay_ids is not None else None)
    cache = None
    output: list[int] = []
    before = model.counters() if phase_stats else {}
    after_first = {}
    start = perf_counter_ns()
    timestamps: list[int] = []
    finish = "length"
    qsa_args = {"qsa_unpadded": True} if model.qsa_decode else {}
    segments = model.segments
    if model.short_segments is not None and len(tokens) + limit <= model.short_segments.short.capacity:
        segments = model.short_segments
    if model.sparse_segments is not None and model.sparse_segments.supports_sparse(len(tokens), limit):
        segments = model.sparse_segments
    reservation_args: dict[str, Any] = {}
    dynamic = limit > 1 and segments is not None and segments.short is None and segments is not model.sparse_segments
    if model.reserve_qsa_kv and dynamic:
        from .qwen4_qsa import ReservedQSAKV

        reservation_args["qsa_decode_kv"] = ReservedQSAKV(len(tokens) + limit - 1)
    if model.optimize_qsa_index and dynamic:
        from .qwen4_qsa import QSAIndexWorkspace

        reservation_args["qsa_index_workspace"] = QSAIndexWorkspace(len(tokens) + limit - 1)
    history = list(tokens) if model.host_ple else None
    if verify_tokens and (verify_tokens != 4 or not model.supports_verification or segments is None
                          or segments is not model.sparse_segments or replay is not None or history is None):
        raise ValueError("width-4 verification requires free-running sparse graphs, all integer Q8 projections, "
                         "indexed-q8, shared and joined projections, BF16 hyper GEMV, fused GDN with convolution "
                         "and output norm, resident GPU routing and integer gate/up and down activations")
    attempted = accepted = retry_at = 0
    while len(output) < limit:
        step = len(output)
        if verify_tokens and step >= retry_at and step + verify_tokens <= limit:
            draft = draft_suffix(output, verify_tokens)
            if draft and (ignore_eos or model.eos.isdisjoint(draft)):
                assert segments is not None and history is not None
                attempted += 1
                match = _verify_draft(segments, cache, device, history, [output[-1], *draft])
                if match is not None:
                    # Each returned ID comes from the target, including the bonus token.
                    ids, verified = match
                    accepted += 1
                    output.extend(verified)
                    timestamps.extend([perf_counter_ns() - start] * len(verified))
                    if not ignore_eos and verified[-1] in model.eos:
                        finish = "stop"
                        break
                    continue
                retry_at = step + 2 * verify_tokens
        # A failed block commits nothing. Retry the same position on the scalar graph.
        if replay is not None and step:
            ids = replay[step - 1]
        if step == 0:
            logits, cache = prefill_prompt(model, ids, prefill_chunk_tokens)
        elif segments is not None:
            if step == 1:
                segments.begin_request(cache)
            if history is not None:
                history.append(replay_ids[step - 1] if replay_ids is not None else output[-1])
            logits = segments.step(
                ids, cache, len(tokens) + step - 1, qsa_unpadded=model.qsa_decode is not None, ple_history=history,
                **reservation_args,
            )
        else:
            result = model.model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1, **qsa_args)
            cache = getattr(result, "cache", None)
            if cache is None:
                cache = result.past_key_values
            logits = result.logits
        ids = logits[:, -1].argmax(dim=-1, keepdim=True)
        token = int(ids.item())
        timestamps.append(perf_counter_ns() - start)
        if phase_stats and step == 0:
            after_first = model.counters()
        output.append(token)
        if not ignore_eos and token in model.eos:
            finish = "stop"
            break
    result = {"input_ids": tokens, "output_ids": output, "finish_reason": finish, "token_ns": timestamps}
    if verify_tokens:
        result["verification"] = {"width": verify_tokens, "attempted": attempted, "accepted": accepted}
    if replay_ids is not None:
        result["replay_ids"] = replay_ids
    if phase_stats:
        after = model.counters()
        result["phases"] = {
            "prefill": {key: after_first[key] - before[key] for key in before},
            "decode": {key: after[key] - after_first[key] for key in before},
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--token-ids", required=True, help="Comma-separated input token IDs")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--context-tokens", type=int, default=_CONTEXT_LIMIT)
    parser.add_argument("--prefill-chunk-tokens", type=int)
    parser.add_argument("--expert-cache-mib", type=int, default=1024)
    parser.add_argument("--device", choices=("rocm", "cpu"), default="rocm")
    parser.add_argument(
        "--blas-policy", choices=("rocblas", "inherit"), default="rocblas",
        help="Select rocBLAS at startup on ROCm or inherit PyTorch's policy",
    )
    parser.add_argument("--compute-dtype", choices=("bfloat16", "float32"))
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--packed-expert-decode", action="store_true")
    parser.add_argument("--packed-expert-prefill", action="store_true")
    parser.add_argument("--indexed-qsa-prefill", action="store_true")
    parser.add_argument("--q8-projections", choices=("gdn", "head", "all"))
    parser.add_argument("--fused-gdn-decode", action="store_true")
    parser.add_argument("--fused-gdn-prefill", action="store_true")
    parser.add_argument(
        "--gdn-prefill-scan", choices=("reference", "paired-updates", "paired-updates-graph"), default="reference",
    )
    parser.add_argument("--fused-q8-prefill-dequant", action="store_true")
    parser.add_argument("--qsa-decode", choices=("indexed", "indexed-q8"))
    parser.add_argument("--reserve-qsa-kv", action="store_true")
    parser.add_argument("--qsa-shared-q8", action="store_true")
    parser.add_argument("--resident-expert-routing", choices=("cpu", "gpu"))
    parser.add_argument("--q8-shared-experts", action="store_true")
    parser.add_argument("--graph-decode-blocks", action="store_true")
    parser.add_argument("--decode-segments", choices=("eager", "graph"))
    parser.add_argument("--expert-activation", choices=("bf16", "gate-up", "all"), default="bf16")
    parser.add_argument("--tune-expert-rows", action="store_true")
    parser.add_argument("--fuse-gdn-output-norm", action="store_true")
    parser.add_argument("--fused-hyper-connection", action="store_true")
    parser.add_argument("--integer-q8-projections", action="store_true")
    parser.add_argument("--gdn-q8-global-cache", action="store_true", help="Use the .cg hint for grouped GDN weights")
    parser.add_argument("--sparse-qsa-graph", action="store_true", help="Capture sparse Decode within the context budget")
    parser.add_argument("--verify-tokens", choices=(4,), type=int, default=0,
                        help="Verify three suffix guesses and emit up to four greedy tokens per block")
    parser.add_argument("--short-qsa-graph", action="store_true")
    parser.add_argument("--fused-gdn-conv", action="store_true")
    parser.add_argument("--direct-qsa-index", action="store_true")
    parser.add_argument("--optimize-qsa-index", action="store_true", help="Reuse FP32 index history and fuse KV index expansion")
    parser.add_argument("--joined-quantized-projections", action="store_true")
    parser.add_argument("--host-ple", action="store_true")
    parser.add_argument("--prefetch-ple", action="store_true", help="Hint the mapped PLE pages before gathering rows")
    parser.add_argument("--bf16-hyper-gemv", action="store_true")
    args = parser.parse_args()
    try:
        if args.sparse_qsa_graph and args.blas_policy != "rocblas":
            raise ValueError("sparse graphs require the validated rocBLAS policy")
        if args.rounds < 1:
            raise ValueError("rounds must be positive")
        if args.device == "rocm" and (not torch.version.hip or not torch.cuda.is_available()):
            raise ValueError("ROCm requires a HIP-enabled Torch build and visible GPU")
        device = torch.device("cuda", 0) if args.device == "rocm" else torch.device("cpu")
        blas_policy = configure_qwen4_blas(device, args.blas_policy)
        tokens = [int(item) for item in args.token_ids.split(",")]
        start = perf_counter_ns()
        with open_qwen4_gguf(args.model) as gguf:
            compute_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}.get(args.compute_dtype)
            model = load_reference(
                gguf, args.config, device, args.expert_cache_mib, compute_dtype=compute_dtype,
                packed_decode=args.packed_expert_decode, q8_projections=args.q8_projections,
                fused_gdn=args.fused_gdn_decode, qsa_decode=args.qsa_decode, resident_routing=args.resident_expert_routing,
                q8_shared_experts=args.q8_shared_experts, graph_decode_blocks=args.graph_decode_blocks,
                decode_segments=args.decode_segments, expert_activation=args.expert_activation,
                fused_hyper_connection=args.fused_hyper_connection, integer_q8_projections=args.integer_q8_projections,
                short_qsa_graph=args.short_qsa_graph, fused_gdn_conv=args.fused_gdn_conv,
                direct_qsa_index=args.direct_qsa_index, joined_quantized_projections=args.joined_quantized_projections,
                host_ple=args.host_ple, prefetch_ple=args.prefetch_ple, bf16_hyper_gemv=args.bf16_hyper_gemv,
                packed_expert_prefill=args.packed_expert_prefill, indexed_qsa_prefill=args.indexed_qsa_prefill,
                blas_policy=blas_policy,
                fused_gdn_prefill=args.fused_gdn_prefill,
                fused_q8_prefill_dequant=args.fused_q8_prefill_dequant,
                gdn_prefill_scan=args.gdn_prefill_scan,
                reserve_qsa_kv=args.reserve_qsa_kv,
                qsa_shared_q8=args.qsa_shared_q8,
                gdn_q8_global_cache=args.gdn_q8_global_cache,
                optimize_qsa_index=args.optimize_qsa_index,
                tune_expert_rows=args.tune_expert_rows,
                fuse_gdn_output_norm=args.fuse_gdn_output_norm,
                sparse_qsa_capacity=args.context_tokens if args.sparse_qsa_graph else 0,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            load_ns = perf_counter_ns() - start
            results = [generate(model, tokens, args.max_new_tokens, ignore_eos=args.ignore_eos, phase_stats=True,
                                context_tokens=args.context_tokens, prefill_chunk_tokens=args.prefill_chunk_tokens,
                                verify_tokens=args.verify_tokens)
                       for _ in range(args.rounds)]
            print(json.dumps({
                "device": str(device), "load_ns": load_ns, "trials": results, "blas_policy": blas_policy,
                "context_tokens": args.context_tokens, "prefill_chunk_tokens": args.prefill_chunk_tokens,
                "packed_expert_prefill": args.packed_expert_prefill, "indexed_qsa_prefill": args.indexed_qsa_prefill,
                "packed_expert_decode": args.packed_expert_decode or args.resident_expert_routing is not None, "q8_projections": args.q8_projections,
                "fused_gdn_decode": args.fused_gdn_decode, "qsa_decode": args.qsa_decode,
                "fused_gdn_prefill": args.fused_gdn_prefill,
                "gdn_prefill_scan": args.gdn_prefill_scan,
                "reserve_qsa_kv": args.reserve_qsa_kv,
                "qsa_shared_q8": args.qsa_shared_q8,
                "gdn_q8_global_cache": args.gdn_q8_global_cache,
                "optimize_qsa_index": args.optimize_qsa_index,
                "tune_expert_rows": args.tune_expert_rows,
                "fuse_gdn_output_norm": args.fuse_gdn_output_norm,
                "fused_q8_prefill_dequant": args.fused_q8_prefill_dequant,
                "resident_expert_routing": args.resident_expert_routing,
                "q8_shared_experts": args.q8_shared_experts, "graph_decode_blocks": args.graph_decode_blocks,
                "decode_segments": args.decode_segments, "expert_activation": args.expert_activation,
                "segment_graph_replays": model.segments.replays if model.segments else 0,
                "fused_hyper_connection": args.fused_hyper_connection,
                "integer_q8_projections": args.integer_q8_projections,
                "sparse_qsa_graph": args.sparse_qsa_graph,
                "sparse_qsa_layer_replays": model.sparse_segments.sparse_replays if model.sparse_segments else 0,
                "short_qsa_graph_replays": model.short_segments.replays if model.short_segments else 0,
                "fused_gdn_conv": args.fused_gdn_conv, "direct_qsa_index": args.direct_qsa_index,
                "joined_quantized_projections": args.joined_quantized_projections,
                "host_ple": args.host_ple,
                "prefetch_ple": args.prefetch_ple,
                "bf16_hyper_gemv": args.bf16_hyper_gemv,
                **model.counters(),
                "expert_cache_bytes": model.experts.bytes,
            }, indent=2))
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        print(f"litemaas-qwen4: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
