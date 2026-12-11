"""Replay fixed Decode inputs across mixed prompt lengths in one Qwen4 graph workspace."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

import torch

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import generate, load_reference
from run_qwen4_comparison import PROMPTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--optimized", action="store_true", help="Exercise static and dynamic Decode workspaces")
    args = parser.parse_args()
    device = torch.device("cuda", 0)
    requests = [(100,), PROMPTS[-1], PROMPTS[1], PROMPTS[-1] * 32, (100,)]
    if args.optimized:
        pattern = PROMPTS[-1] * 4
        requests += [pattern[:120], pattern[:121], pattern[:120]]
    measurements = []
    with open_qwen4_gguf(args.model) as checkpoint:
        graph = load_reference(
            checkpoint, args.config, device, 4096,
            resident_routing="gpu", q8_projections="all", fused_gdn=True, qsa_decode="indexed-q8",
            q8_shared_experts=True, graph_decode_blocks=True, decode_segments="graph",
            expert_activation="all" if args.optimized else "bf16",
            fused_hyper_connection=args.optimized, integer_q8_projections=args.optimized,
            fused_gdn_conv=args.optimized, direct_qsa_index=args.optimized,
            joined_quantized_projections=args.optimized, host_ple=args.optimized, short_qsa_graph=args.optimized,
            bf16_hyper_gemv=args.optimized,
        )
        reference = replace(graph, segments=None, short_segments=None, host_ple=False)
        assert graph.segments is not None
        for prompt in requests:
            expected = generate(reference, list(prompt), 8, ignore_eos=True, phase_stats=True)
            replay = expected["output_ids"][:-1]
            actual = generate(graph, list(prompt), 8, ignore_eos=True, phase_stats=True, replay_ids=replay)
            measurements.append({
                "input_ids": prompt,
                "reference_output_ids": expected["output_ids"],
                "graph_output_ids": actual["output_ids"],
                "replay_ids": replay,
                "phases_match": expected["phases"] == actual["phases"],
                "graphs_captured": len(graph.segments.graphs),
                "graph_replays_total": graph.segments.replays,
                "short_graph_replays_total": graph.short_segments.replays if graph.short_segments else 0,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(measurements, indent=2) + "\n")
    if any(row["reference_output_ids"] != row["graph_output_ids"] or not row["phases_match"]
           for row in measurements):
        raise SystemExit("segment replay differs from the reference")


if __name__ == "__main__":
    main()
