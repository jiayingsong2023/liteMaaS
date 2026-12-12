"""Repeat Qwen4 GDN Prefill comparisons on one loaded Radeon model."""

import argparse
from itertools import permutations
import json
from pathlib import Path
from typing import Literal

import torch
import transformers

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import GDNScanMode, generate, load_reference
from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet
from run_qwen4_comparison import PROMPTS


Mode = Literal["reference", "packed", "paired-updates"]
MODES: tuple[Mode, ...] = ("reference", "packed", "paired-updates")
SCANS: dict[Mode, GDNScanMode] = {
    "reference": "reference", "packed": "reference", "paired-updates": "paired-updates",
}
OUTPUT_TOKENS = 24
CHUNK_TOKENS = 2048


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, choices=(4096, 32768), required=True)
    parser.add_argument("--blocks", type=int, choices=(3, 6), default=3)
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("the benchmark requires HIP Torch and a visible GPU")
    device = torch.device("cuda", 0)
    pattern = PROMPTS[-1]
    prompt_length = args.context - OUTPUT_TOKENS
    prompt = list((pattern * ((prompt_length + len(pattern) - 1) // len(pattern)))[:prompt_length])
    rotate = tuple(MODES[i:] + MODES[:i] for i in range(len(MODES)))
    orders = rotate if args.blocks == 3 else tuple(permutations(MODES))
    warmups: list[dict[str, object]] = []
    trials: list[dict[str, object]] = []
    report = {
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "transformers": transformers.__version__,
        "model": args.model.name,
        "context_tokens": args.context,
        "prompt_pattern": pattern,
        "prompt_tokens": prompt_length,
        "output_tokens": OUTPUT_TOKENS,
        "prefill_chunk_tokens": CHUNK_TOKENS,
        "indexed_qsa_prefill": args.context == 32768,
        "orders": orders,
        "warmups": warmups,
        "trials": trials,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pending = args.output.with_suffix(".tmp")
    expected: object = None
    matches = True
    with open_qwen4_gguf(args.model) as checkpoint:
        model = load_reference(
            checkpoint, args.config, device, 4096, q8_projections="all", fused_gdn=True,
            qsa_decode="indexed-q8", resident_routing="gpu", q8_shared_experts=True,
            decode_segments="graph", expert_activation="all", fused_hyper_connection=True,
            integer_q8_projections=True, fused_gdn_conv=True, direct_qsa_index=True,
            joined_quantized_projections=True, host_ple=True, bf16_hyper_gemv=True,
            packed_expert_prefill=True, indexed_qsa_prefill=args.context == 32768,
        )
        layers = [layer for layer in model.model.modules() if isinstance(layer, SingleTokenGatedDeltaNet)]
        if not layers:
            raise RuntimeError("no GDN layers found")
        for block, order in enumerate((MODES, *orders)):
            for mode in order:
                for layer in layers:
                    layer.fused_prefill = mode != "reference"
                    layer.prefill_scan_mode = SCANS[mode]
                torch.cuda.synchronize(device)
                result = generate(
                    model, prompt, OUTPUT_TOKENS, ignore_eos=True, phase_stats=True,
                    context_tokens=args.context, prefill_chunk_tokens=CHUNK_TOKENS,
                )
                ids = result["output_ids"]
                timestamps = result["token_ns"]
                if not isinstance(ids, list) or not isinstance(timestamps, list):
                    raise RuntimeError("expected token IDs and timestamps from generate")
                if len(ids) != OUTPUT_TOKENS or len(timestamps) != OUTPUT_TOKENS:
                    raise RuntimeError("generation ended before completing the token budget")
                if expected is None:
                    expected = ids
                match = ids == expected
                matches &= match
                ttft = timestamps[0] / 1e9
                decode = (OUTPUT_TOKENS - 1) * 1e9 / (timestamps[-1] - timestamps[0])
                (trials if block else warmups).append({
                    "block": block, "mode": mode, "ttft_s": ttft, "decode_tok_s": decode,
                    "token_ns": timestamps, "output_ids": ids, "reference_match": match,
                    "phases": result["phases"],
                })
                pending.write_text(json.dumps(report, indent=2) + "\n")
                pending.replace(args.output)
                print(f"{args.context} block={block} {mode} TTFT={ttft:.3f} s "
                      f"Decode={decode:.2f} tok/s token_match={match}", flush=True)
    if not matches:
        raise SystemExit("generated token IDs differ; inspect the recorded outputs")


if __name__ == "__main__":
    main()
