"""Map Qwen4 text GGUF tensor layouts to the Transformers reference model."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from math import prod
from types import MappingProxyType
from typing import Literal

import torch

from .gguf import MetadataValue, TensorInfo

type RowReader = Callable[[str, int, int], torch.Tensor]
type Operation = Literal["identity", "norm", "decay", "v_rows", "v_columns", "qkv", "expert_pair"]


@dataclass(frozen=True, slots=True)
class TensorRows:
    tensor: str
    start: int
    shape: tuple[int, ...]

    @property
    def count(self) -> int:
        return prod(self.shape[:-1])


@dataclass(frozen=True, slots=True)
class WeightSpec:
    parts: tuple[TensorRows, ...]
    shape: tuple[int, ...]
    operation: Operation = "identity"
    groups: int = 0
    values_per_group: int = 0
    v_width: int = 0


@dataclass(frozen=True, slots=True)
class WeightPlan:
    parameters: Mapping[str, WeightSpec]
    ple_tensor: TensorInfo
    ple_buffers: Mapping[str, tuple[int, ...]]


def _positive_int(metadata: Mapping[str, MetadataValue], name: str) -> int:
    value = metadata.get(f"qwen4exp.{name}")
    if type(value) is not int or value <= 0:
        raise ValueError(f"invalid Qwen4 metadata: {name}")
    return value


def _int_array(metadata: Mapping[str, MetadataValue], name: str, count: int) -> tuple[int, ...]:
    value = metadata.get(f"qwen4exp.{name}")
    if not isinstance(value, tuple) or len(value) != count or any(type(item) is not int for item in value):
        raise ValueError(f"invalid Qwen4 metadata array: {name}")
    return tuple(item for item in value if isinstance(item, int))


def qwen4_weight_plan(
    metadata: Mapping[str, MetadataValue], tensors: Mapping[str, TensorInfo],
) -> WeightPlan:
    """Validate the exported Qwen4 text layout and assign each packed tensor to its consumers."""
    if metadata.get("general.architecture") != "qwen4exp":
        raise ValueError("expected the qwen4exp GGUF text layout")
    layer_count = _positive_int(metadata, "block_count")
    hidden = _positive_int(metadata, "embedding_length")
    expert_count = _positive_int(metadata, "expert_count")
    expert_width = _positive_int(metadata, "expert_feed_forward_length")
    shared_width = _positive_int(metadata, "expert_shared_feed_forward_length")
    branches = _positive_int(metadata, "hyper_connection.count")
    rank = _positive_int(metadata, "hyper_connection.low_rank")
    split_hidden = hidden * branches
    groups = _positive_int(metadata, "ssm.group_count")
    v_heads = _positive_int(metadata, "ssm.time_step_rank")
    v_dim = _positive_int(metadata, "ssm.inner_size")
    k_dim = groups * _positive_int(metadata, "ssm.state_size")
    conv = _positive_int(metadata, "ssm.conv_kernel")
    if v_heads % groups or v_dim % v_heads:
        raise ValueError("invalid Qwen4 recurrent-attention dimensions")
    v_width = v_dim // v_heads
    v_per_group = v_heads // groups
    recurrent = metadata.get("qwen4exp.attention.recurrent_layers")
    if not isinstance(recurrent, tuple) or len(recurrent) != layer_count or any(
        type(value) is not bool for value in recurrent
    ):
        raise ValueError("invalid Qwen4 recurrent layer mask")
    q_heads = _positive_int(metadata, "attention.head_count")
    kv_heads = _positive_int(metadata, "attention.head_count_kv")
    head_width = _positive_int(metadata, "attention.key_length")
    idx_width = _positive_int(metadata, "attention.indexer.key_length")
    idx_heads = _positive_int(metadata, "attention.indexer.head_count")
    idx_q_rows = idx_heads * idx_width

    expected_tensors: set[str] = set()
    specs: dict[str, WeightSpec] = {}

    def tensor(name: str, shape: tuple[int, ...]) -> TensorInfo:
        info = tensors.get(name)
        if info is None or info.dimensions != shape[::-1]:
            raise ValueError(f"{name} must have tensor shape {shape}")
        expected_tensors.add(name)
        return info

    def raw(name: str, shape: tuple[int, ...]) -> TensorRows:
        tensor(name, shape)
        return TensorRows(name, 0, shape)

    def assign(
        name: str, rows: tuple[TensorRows, ...], shape: tuple[int, ...], op: Operation = "identity",
    ) -> None:
        specs[name] = WeightSpec(rows, shape, op, groups, v_per_group, v_width)

    def whole(
        target: str, source: str, shape: tuple[int, ...],
        op: Operation = "identity", *, target_shape: tuple[int, ...] | None = None,
    ) -> None:
        assign(target, (raw(source, shape),), target_shape or shape, op)

    def split(
        packed: str, cols: int, targets: tuple[tuple[str, int, Operation], ...],
    ) -> None:
        tensor(packed, (sum(count for _, count, _ in targets), cols))
        start = 0
        for name, count, op in targets:
            shape = (count, cols)
            assign(name, (TensorRows(packed, start, shape),), shape, op)
            start += count

    embedding = tensors.get("token_embd.weight")
    if embedding is None or len(embedding.dimensions) != 2:
        raise ValueError("missing Qwen4 token embeddings")
    vocab = embedding.dimensions[1]
    whole("model.embed_tokens.weight", "token_embd.weight", (vocab, hidden))
    whole("lm_head.weight", "output.weight", (vocab, hidden))
    mixer = "model.hyper_connection_mixer."
    whole(mixer + "hc_norm.weight", "output_hc_norm.weight", (split_hidden,), "norm")
    whole(mixer + "input_mix_weight_down.weight", "output_hc_down.weight", (rank, split_hidden))
    whole(mixer + "input_mix_weight_up.weight", "output_hc_up.weight", (split_hidden, rank))

    for layer, is_recurrent in enumerate(recurrent):
        src, dst = f"blk.{layer}.", f"model.layers.{layer}."
        for prefix, component in (("hc_attn", "attn_hyper_connection"), ("hc_ffn", "mlp_hyper_connection")):
            stem = f"{dst}{component}."
            whole(stem + "hc_norm.weight", f"{src}{prefix}_norm.weight", (split_hidden,), "norm")
            whole(stem + "input_mix_weight_up.weight", f"{src}{prefix}_up.weight", (split_hidden, rank))
            split(f"{src}{prefix}_down_inject.weight", split_hidden, (
                (stem + "input_mix_weight_down.weight", rank, "identity"),
                (stem + "block_inject_weight.weight", branches, "identity"),
            ))
        whole(dst + "mlp.gate.weight", src + "ffn_gate_inp.weight", (expert_count, hidden))
        whole(dst + "mlp.shared_expert_gate.weight", src + "ffn_gate_inp_shexp.weight", (hidden,),
              target_shape=(1, hidden))
        for component in ("gate", "up", "down"):
            shape = (hidden, shared_width) if component == "down" else (shared_width, hidden)
            whole(dst + f"mlp.shared_expert.{component}_proj.weight", src + f"ffn_{component}_shexp.weight", shape)
        assign(dst + "mlp.experts.gate_up_proj", (
            raw(src + "ffn_gate_exps.weight", (expert_count, expert_width, hidden)),
            raw(src + "ffn_up_exps.weight", (expert_count, expert_width, hidden)),
        ), (expert_count, 2 * expert_width, hidden), "expert_pair")
        whole(dst + "mlp.experts.down_proj", src + "ffn_down_exps.weight", (expert_count, hidden, expert_width))

        if is_recurrent:
            stem = dst + "linear_attn."
            qkv_rows = 2 * k_dim + v_dim
            split(src + "attn_qkv_gate.weight", hidden, (
                (stem + "in_proj_qkv.weight", qkv_rows, "qkv"),
                (stem + "in_proj_z.weight", v_dim, "v_rows"),
            ))
            split(src + "ssm_beta_alpha.weight", hidden, (
                (stem + "in_proj_b.weight", v_heads, "v_rows"),
                (stem + "in_proj_a.weight", v_heads, "v_rows"),
            ))
            whole(stem + "A_log", src + "ssm_a", (v_heads,), "decay")
            whole(stem + "dt_bias", src + "ssm_dt.bias", (v_heads,), "v_rows")
            whole(stem + "norm.weight", src + "ssm_norm.weight", (v_width,))
            whole(stem + "conv1d.weight", src + "ssm_conv1d.weight", (qkv_rows, conv), "qkv",
                  target_shape=(qkv_rows, 1, conv))
            whole(stem + "out_proj.weight", src + "ssm_out.weight", (hidden, v_dim), "v_columns")
        else:
            stem = dst + "self_attn."
            whole(stem + "q_proj.weight", src + "attn_q.weight", (2 * q_heads * head_width, hidden))
            whole(stem + "k_proj.weight", src + "attn_k.weight", (kv_heads * head_width, hidden))
            whole(stem + "v_proj.weight", src + "attn_v.weight", (kv_heads * head_width, hidden))
            whole(stem + "o_proj.weight", src + "attn_output.weight", (hidden, q_heads * head_width))
            for name in ("q", "k"):
                whole(stem + f"{name}_norm.weight", src + f"attn_{name}_norm.weight", (head_width,), "norm")
                whole(stem + f"indexer.{name}_layernorm.weight", src + f"indexer.{name}_norm.weight",
                      (idx_width,), "norm")
            assign(stem + "indexer.index_qk_proj.weight", (
                raw(src + "indexer.q_proj.weight", (idx_q_rows, hidden)),
                raw(src + "indexer.k_proj.weight", (idx_width, hidden)),
            ), (idx_q_rows + idx_width, hidden))

    ple_ids = _int_array(metadata, "ple.layers", 1)
    ple_layer = ple_ids[0]
    if not 0 <= ple_layer < layer_count:
        raise ValueError("invalid Qwen4 PLE layer")
    ngram_order = _positive_int(metadata, "ple.ngram_size")
    ngram_heads = (ngram_order - 1) * _positive_int(metadata, "ple.heads_per_ngram")
    row_width = _positive_int(metadata, "embedding_length_per_layer_input")
    ple_width = row_width * ngram_heads
    ple_conv = _positive_int(metadata, "ple.conv_kernel")
    src, dst = f"blk.{ple_layer}.", f"model.layers.{ple_layer}.ple."
    whole(dst + "key_proj.weight", src + "ple_key.weight", (split_hidden, ple_width))
    whole(dst + "value_proj.weight", src + "ple_value.weight", (hidden, ple_width))
    for name in ("key", "query", "conv"):
        whole(dst + f"norm_{name}.weight", src + f"ple_norm_{name}.weight", (split_hidden,), "norm")
    whole(dst + "conv1d.weight", src + "ple_conv1d.weight", (split_hidden, ple_conv),
          target_shape=(split_hidden, 1, ple_conv))

    table = tensors.get("per_layer_token_embd.weight")
    if table is None or len(table.dimensions) != 2 or table.dimensions[0] != row_width:
        raise ValueError("invalid Qwen4 PLE embedding table")
    expected_tensors.add(table.name)
    sizes = _int_array(metadata, "ple.head_vocab_sizes", ngram_heads)
    offsets = _int_array(metadata, "ple.head_offsets", ngram_heads)
    expected_offset = 0
    for offset, size in zip(offsets, sizes, strict=True):
        if offset != expected_offset or size <= 0 or offset + size > table.dimensions[1]:
            raise ValueError("invalid Qwen4 PLE hash ranges")
        expected_offset += size
    buffer_prefix = dst + "ple_embedding."
    buffers = {
        buffer_prefix + "ngram_heads_vocab_sizes": sizes,
        buffer_prefix + "ngram_heads_offsets": offsets,
        buffer_prefix + "layer_multipliers": _int_array(metadata, "ple.layer_multipliers", ngram_order),
    }
    unused = set(tensors).difference(expected_tensors)
    if unused:
        raise ValueError(f"unexpected Qwen4 text tensors: {', '.join(sorted(unused)[:8])}")
    return WeightPlan(MappingProxyType(specs), table, MappingProxyType(buffers))


def _undo_v_order(tensor: torch.Tensor, axis: int, spec: WeightSpec, width: int) -> torch.Tensor:
    """Restore grouped value-head order expected by the reference Gated DeltaNet."""
    shape = tensor.shape
    expanded = tensor.reshape(*shape[:axis], spec.values_per_group, spec.groups, width, *shape[axis + 1:])
    return expanded.transpose(axis, axis + 1).reshape(shape)


def restore_gdn_order(
    tensor: torch.Tensor, spec: WeightSpec, *, values_per_column: int = 1,
) -> torch.Tensor:
    """Apply the same grouped-head permutation to dense weights or packed blocks."""
    if spec.operation == "v_rows":
        width = tensor.shape[0] // (spec.groups * spec.values_per_group)
        return _undo_v_order(tensor, 0, spec, width)
    if spec.operation == "v_columns":
        return _undo_v_order(tensor, 1, spec, spec.v_width // values_per_column)
    if spec.operation == "qkv":
        tail = spec.groups * spec.values_per_group * spec.v_width
        query_key, grouped_value = tensor.split((tensor.shape[0] - tail, tail), dim=0)
        return torch.cat((query_key, _undo_v_order(grouped_value, 0, spec, spec.v_width)), dim=0)
    return tensor


def materialize_weight(spec: WeightSpec, read: RowReader, *, expert: int | None = None) -> torch.Tensor:
    """Decode one reference parameter or a single expert's slice."""
    if expert is not None and (len(spec.shape) != 3 or not 0 <= expert < spec.shape[0]):
        raise ValueError("expert index does not match this weight")

    values: list[torch.Tensor] = []
    for part in spec.parts:
        shape = part.shape if expert is None else part.shape[1:]
        count = prod(shape[:-1])
        start = part.start if expert is None else part.start + expert * count
        values.append(read(part.tensor, start, count).reshape(shape))
    value = values[0] if len(values) == 1 else torch.cat(values, dim=-2 if spec.operation == "expert_pair" else 0)

    op = spec.operation
    if op == "norm":
        value = value.float() - 1
    elif op == "decay":
        value = _undo_v_order(-value.float(), 0, spec, 1).log()
    else:
        value = restore_gdn_order(value, spec)
    return value.reshape(spec.shape if expert is None else spec.shape[1:])
