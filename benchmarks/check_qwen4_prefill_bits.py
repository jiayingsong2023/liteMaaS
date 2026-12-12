"""Compare Q8 Prefill materialization through real-model logits and cache state."""

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import load_reference
from mini_pd_engine.qwen4_q8 import Q8Projection
from run_qwen4_comparison import PROMPTS


def tensor_leaves(value: Any, path: str, tensors: dict[str, torch.Tensor]) -> None:
    if isinstance(value, torch.Tensor):
        tensors[path] = value
    elif isinstance(value, dict):
        for key, item in value.items():
            tensor_leaves(item, f"{path}.{key}", tensors)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            tensor_leaves(item, f"{path}.{index}", tensors)


def cache_tensors(cache: Any) -> dict[str, torch.Tensor]:
    fields = (
        "keys", "values", "compressed_states", "compression_tails",
        "conv_states", "recurrent_states", "cumulative_length_linear",
    )
    tensors: dict[str, torch.Tensor] = {}
    for index, layer in enumerate(cache.layers):
        for field in fields:
            tensor_leaves(getattr(layer, field, None), f"{index}.{field}", tensors)
    return tensors


def equal_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(
        a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8),
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4072)
    parser.add_argument("--chunk-tokens", type=int, default=2048)
    parser.add_argument("--indexed-qsa-prefill", action="store_true")
    args = parser.parse_args()
    if args.context < 1 or args.chunk_tokens < 1:
        parser.error("context and chunk sizes must be positive")
    rng = torch.Generator().manual_seed(77)
    mixed = torch.randint(100, 23000, (259,), generator=rng).tolist()
    pattern = PROMPTS[-1]
    prompt = (pattern * ((args.context + len(pattern) - 1) // len(pattern)))[:args.context]
    records = []
    with open_qwen4_gguf(args.model) as gguf:
        reference = load_reference(
            gguf, args.config, torch.device("cuda", 0), 4096,
            q8_projections="all", qsa_decode="indexed-q8", fused_gdn=True, resident_routing="gpu",
            q8_shared_experts=True, integer_q8_projections=True, fused_hyper_connection=True,
            joined_quantized_projections=True, bf16_hyper_gemv=True, packed_expert_prefill=True,
            indexed_qsa_prefill=args.indexed_qsa_prefill,
        )
        projections = [m for m in reference.model.modules() if isinstance(m, Q8Projection)]
        for ids, chunk_size in ((mixed, 127), (prompt, args.chunk_tokens)):
            cache = [None, None]
            position = 0
            for chunk in torch.tensor([ids], device="cuda").split(chunk_size, dim=-1):
                results = []
                for variant in (0, 1):
                    for projection in projections:
                        projection.fused_prefill_dequant = bool(variant)
                    output = reference.model(
                        input_ids=chunk, cache=cache[variant], use_cache=True, logits_to_keep=1, qsa_unpadded=True,
                    )
                    cache[variant] = output.past_key_values
                    results.append(output.logits)
                position += chunk.shape[-1]
                a, b = (cache_tensors(state) for state in cache)
                differences = [
                    name for name in sorted(a.keys() | b.keys())
                    if name not in a or name not in b or not equal_bits(a[name], b[name])
                ]
                records.append({
                    "prompt_tokens": len(ids), "tokens_consumed": position, "logits_bitwise_equal": equal_bits(*results),
                    "cache_tensors_compared": len(a), "cache_mismatches": differences,
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")
    if any(not row["logits_bitwise_equal"] or row["cache_mismatches"] for row in records):
        raise SystemExit("Qwen4 Prefill logits or cache tensors differ at the bit level")


if __name__ == "__main__":
    main()
