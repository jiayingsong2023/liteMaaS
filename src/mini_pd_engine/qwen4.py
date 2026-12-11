"""A text-only Qwen4 GGUF reference path using Torch and the Transformers forward."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from dataclasses import dataclass
import json
from math import prod
from pathlib import Path
import sys
from time import perf_counter_ns

import torch
from torch import nn
from torch.nn import functional as F

from .gguf import Qwen4GGUF, open_qwen4_gguf
from .gguf_quant import BLOCK_LAYOUTS, decode_blocks
from .qwen4_weights import WeightSpec, materialize_weight, qwen4_weight_plan

_CONTEXT_LIMIT = 4096
_READ_LIMIT = 8 << 20


class GGUFWeights:
    """Read quantized ranges on demand and bound dense dequantization scratch."""

    def __init__(self, checkpoint: Qwen4GGUF, device: torch.device, dtype: torch.dtype) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.dtype = dtype
        self.packed_bytes_read = 0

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
            with self.checkpoint.tensor_rows(name, start, count) as data:
                return self._decode(bytearray(data), tensor.type_id).view(count, width)
        result = torch.empty((count, width), dtype=torch.float32, device=self.device)
        for offset in range(0, count, rows_per_read):
            width_rows = min(rows_per_read, count - offset)
            result[offset:offset + width_rows].copy_(self.read(name, start + offset, width_rows))
        return result

    def gather(self, name: str, indices: torch.Tensor) -> torch.Tensor:
        tensor = self.checkpoint.tensors[name]
        unique, inverse = indices.flatten().unique(sorted=True, return_inverse=True)
        packed = bytearray()
        for row in unique.tolist():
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


class DiskExperts(nn.Module):
    def __init__(
        self, layer: int, weights: GGUFWeights, cache: ExpertCache, gate_up: WeightSpec, down: WeightSpec,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.weights = weights
        self.cache = cache
        self.gate_up = gate_up
        self.down = down

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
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
    experts: ExpertCache
    eos: frozenset[int]


def load_reference(
    checkpoint: Qwen4GGUF, config_file: Path, device: torch.device, expert_mib: int,
    *, compute_dtype: torch.dtype | None = None,
) -> ReferenceModel:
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
    weights = GGUFWeights(checkpoint, device, dtype)
    experts = ExpertCache(expert_mib * 1024**2)

    for layer, module in enumerate(model.model.layers):
        prefix = f"model.layers.{layer}.mlp.experts."
        module.mlp.experts = DiskExperts(
            layer, weights, experts, plan.parameters[prefix + "gate_up_proj"], plan.parameters[prefix + "down_proj"],
        )
    name, _, _ = ple_weight.rpartition(".")
    parent, _, attr = name.rpartition(".")
    setattr(model.get_submodule(parent), attr, DiskEmbedding(weights, plan.ple_tensor.name))

    for qualified, spec in plan.parameters.items():
        if ".mlp.experts." in qualified:
            continue
        parent, _, name = qualified.rpartition(".")
        tensor = materialize_weight(spec, weights.read)
        parameter_dtype = torch.float32 if name == "A_log" else weights.dtype
        model.get_submodule(parent).register_parameter(
            name, nn.Parameter(tensor.to(parameter_dtype), requires_grad=False),
        )
    for qualified, values in plan.ple_buffers.items():
        parent, _, name = qualified.rpartition(".")
        setattr(model.get_submodule(parent), name, torch.tensor(values, dtype=torch.long, device=device))
    model.model.rotary_emb = Qwen4MoeTextRotaryEmbedding(cfg).to(device=device)
    if any(t.device != device for t in (*model.parameters(), *model.buffers())):
        raise RuntimeError("Qwen4 reference model retains uninitialized tensors")
    eos = checkpoint.metadata.get("tokenizer.ggml.eos_token_id")
    if type(eos) is not int or not 0 <= eos < cfg.vocab_size:
        raise ValueError("Qwen4 GGUF has an invalid end-of-generation token")
    return ReferenceModel(model.eval(), weights, experts, frozenset({eos}))


@torch.inference_mode()
def generate(
    model: ReferenceModel, tokens: list[int], limit: int, *, ignore_eos: bool = False,
) -> dict[str, object]:
    vocab = model.model.config.vocab_size
    if not tokens or not 1 <= limit or len(tokens) + limit > _CONTEXT_LIMIT or any(
        not 0 <= token < vocab for token in tokens
    ):
        raise ValueError("invalid prompt IDs or context/output budget")
    device = model.weights.device
    ids = torch.tensor([tokens], dtype=torch.long, device=device)
    cache = None
    output: list[int] = []
    start = perf_counter_ns()
    timestamps: list[int] = []
    finish = "length"
    for _ in range(limit):
        result = model.model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1)
        cache = getattr(result, "cache", None)
        if cache is None:
            cache = result.past_key_values
        ids = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        token = int(ids.item())
        timestamps.append(perf_counter_ns() - start)
        output.append(token)
        if not ignore_eos and token in model.eos:
            finish = "stop"
            break
    return {"input_ids": tokens, "output_ids": output, "finish_reason": finish, "token_ns": timestamps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--token-ids", required=True, help="Comma-separated input token IDs")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--expert-cache-mib", type=int, default=1024)
    parser.add_argument("--device", choices=("rocm", "cpu"), default="rocm")
    parser.add_argument("--compute-dtype", choices=("bfloat16", "float32"))
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    try:
        if args.rounds < 1:
            raise ValueError("rounds must be positive")
        if args.device == "rocm" and (not torch.version.hip or not torch.cuda.is_available()):
            raise ValueError("ROCm requires a HIP-enabled Torch build and visible GPU")
        device = torch.device("cuda", 0) if args.device == "rocm" else torch.device("cpu")
        tokens = [int(item) for item in args.token_ids.split(",")]
        start = perf_counter_ns()
        with open_qwen4_gguf(args.model) as gguf:
            compute_dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}.get(args.compute_dtype)
            model = load_reference(gguf, args.config, device, args.expert_cache_mib, compute_dtype=compute_dtype)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            load_ns = perf_counter_ns() - start
            results = [generate(model, tokens, args.max_new_tokens, ignore_eos=args.ignore_eos)
                       for _ in range(args.rounds)]
            print(json.dumps({
                "device": str(device), "load_ns": load_ns, "trials": results,
                "packed_weight_bytes_read": model.weights.packed_bytes_read,
                "expert_cache_hits": model.experts.hits, "expert_cache_misses": model.experts.misses,
                "expert_cache_bytes": model.experts.bytes,
            }, indent=2))
    except (KeyError, OSError, ValueError, RuntimeError) as error:
        print(f"mini-pd-qwen4: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
