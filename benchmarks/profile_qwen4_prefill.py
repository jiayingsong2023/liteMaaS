"""Time Qwen4 Prefill stages on a warmed, real 32K request."""

import argparse
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack
from functools import wraps
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

from mini_pd_engine import qwen4_gdn_prefill as gdn, qwen4_prefill as moe, qwen4_qsa as qsa
from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import DiskExperts, configure_qwen4_blas, generate, load_reference
from run_qwen4_comparison import PROMPTS
from run_qwen4_gdn_prefill_ab import CHUNK_TOKENS, OUTPUT_TOKENS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--qsa-control", action="store_true", help="Use broadcast scoring and head-first merge")
    mode.add_argument("--qsa-split-channels", type=int, choices=(16, 32, 64), default=64,
                      help="Use the low-register, original, or vectorized split with the optimized indexer")
    parser.add_argument("--paired-experts", action="store_true", help="Materialize every expert pair before projection")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("the profile requires HIP Torch and a visible GPU")
    device = torch.device("cuda", 0)
    blas_policy = configure_qwen4_blas(device)
    context = 32768
    length = context - OUTPUT_TOKENS
    pattern = PROMPTS[-1]
    prompt = list((pattern * ((length + len(pattern) - 1) // len(pattern)))[:length])
    active = False
    chunk = -1
    events: list[tuple[int, str, torch.cuda.Event, torch.cuda.Event]] = []

    def timed(fn: Callable[..., Any], label: str) -> Callable[..., Any]:
        @wraps(fn)
        def measured(*args: Any, **kwargs: Any) -> Any:
            if not active:
                return fn(*args, **kwargs)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            result = fn(*args, **kwargs)
            end.record()
            events.append((chunk, label, start, end))
            return result
        return measured

    with open_qwen4_gguf(args.model) as checkpoint:
        model = load_reference(
            checkpoint, args.config, device, 4096, q8_projections="all", fused_gdn=True,
            qsa_decode="indexed-q8", resident_routing="gpu", q8_shared_experts=True,
            decode_segments="graph", expert_activation="all", fused_hyper_connection=True,
            integer_q8_projections=True, fused_gdn_conv=True, direct_qsa_index=True,
            joined_quantized_projections=True, host_ple=True, bf16_hyper_gemv=True,
            packed_expert_prefill=True, indexed_qsa_prefill=True, fused_gdn_prefill=True,
            gdn_prefill_scan="paired-updates", blas_policy=blas_policy,
        )

        split_channels = 32 if args.qsa_control else args.qsa_split_channels
        for module in model.model.modules():
            if isinstance(module, qsa.SingleTokenQSA):
                module.optimize_prefill = not args.qsa_control
                module.prefill_split_channels = split_channels
            if isinstance(module, DiskExperts) and args.paired_experts:
                module.grouped_prefill = False

        def request() -> dict[str, object]:
            return generate(
                model, prompt, OUTPUT_TOKENS, ignore_eos=True, phase_stats=True,
                context_tokens=context, prefill_chunk_tokens=CHUNK_TOKENS,
            )

        warm = request()
        print("Completed full 32K warmup", flush=True)
        unprofiled = request()
        print("Completed unprofiled 32K control", flush=True)
        root = model.model
        root_forward = timed(root.forward, "chunk")

        @wraps(root.forward)
        def profile_forward(*args: Any, **kwargs: Any) -> Any:
            nonlocal active, chunk
            active = kwargs["input_ids"].shape[-1] > 1
            if active:
                chunk += 1
            try:
                return root_forward(*args, **kwargs)
            finally:
                active = False

        with ExitStack() as patches:
            def wrap(obj: Any, attr: str, label: str) -> None:
                patches.enter_context(patch.object(obj, attr, timed(getattr(obj, attr), label)))

            patches.enter_context(patch.object(root, "forward", profile_forward))
            wrap(hf, "causal_conv1d_forward", "gdn_conv")
            wrap(gdn, "packed_reference_prefill", "gdn_core")
            wrap(gdn, "scan_prefill_chunks", "gdn_scan")
            wrap(gdn, "pack_reference_inputs", "gdn_pack")
            wrap(gdn, "pairwise_decay_masked", "gdn_pairwise_mask")
            wrap(torch.linalg, "solve_triangular", "gdn_triangular")
            wrap(moe, "unpack_experts", "expert_unpack")
            wrap(moe, "_project_group", "grouped_projection")
            wrap(moe, "_project_small_experts", "small_experts")
            wrap(qsa, "indexed_prefill_attention", "qsa_kv_attention")
            wrap(qsa, "prefill_indices", "qsa_indexer")
            wrap(qsa, "_prefill_index_scores", "qsa_index_scores")
            wrap(hf, "select_compression_indices", "qsa_select")
            wrap(hf, "select_topk_indices", "qsa_topk")
            wrap(qsa._prefill_indexed_split, "run", "qsa_split")
            wrap(qsa._merge_splits, "run", "qsa_merge")
            for layer in root.model.layers:
                wrap(layer.mlp, "forward", "moe")
                wrap(layer.mlp.experts, "forward", "routed_experts")
                wrap(layer.mlp.shared_expert, "forward", "shared_expert")
                if hasattr(layer, "linear_attn"):
                    wrap(layer.linear_attn, "forward", "gdn")
                    for attr in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
                        wrap(getattr(layer.linear_attn.reference, attr), "forward", "gdn_in_proj")
                    for attr in ("norm", "out_proj"):
                        wrap(getattr(layer.linear_attn.reference, attr), "forward", "gdn_norm_out")
                if hasattr(layer, "self_attn"):
                    wrap(layer.self_attn, "forward", "qsa")
                    wrap(layer.self_attn.reference.indexer, "forward", "qsa_indexer")
            profiled = request()
        torch.cuda.synchronize(device)

    chunks: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for index, label, start, end in events:
        chunks[index][label].append(start.elapsed_time(end))
    timing = {
        index: {label: {"calls": len(samples), "stream_ms": sum(samples)} for label, samples in sorted(totals.items())}
        for index, totals in sorted(chunks.items())
    }
    report = {
        "model": args.model.name, "device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
        "blas_policy": blas_policy, "context_tokens": context, "prompt_pattern": pattern, "prompt_tokens": length,
        "optimized_qsa_prefill": not args.qsa_control, "qsa_split_channels": split_channels,
        "grouped_prefill": not args.paired_experts,
        "prefill_chunk_tokens": CHUNK_TOKENS, "scan": "paired-updates", "indexed_qsa_prefill": True,
        "requests": {},
        "chunks": timing,
    }
    for label, trial in (("warmup", warm), ("control", unprofiled), ("profiled", profiled)):
        report["requests"][label] = {name: trial[name] for name in ("output_ids", "token_ns", "phases")}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not (warm["output_ids"] == unprofiled["output_ids"] == profiled["output_ids"]):
        raise SystemExit("profiling changed the generated token IDs")
    if len(timing) != (length + CHUNK_TOKENS - 1) // CHUNK_TOKENS:
        raise SystemExit("profiling did not capture every Prefill chunk")


if __name__ == "__main__":
    main()
