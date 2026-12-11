"""Compare cached layer-0 experts on a fixed single-token input and route."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import torch

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import DiskExperts, ExpertCache, GGUFWeights, PackedExpertCache
from mini_pd_engine.qwen4_weights import qwen4_weight_plan

EXPERT_IDS = [37, 15, 230, 4, 190, 222, 54, 100]
SEED = 20261211


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("the benchmark requires HIP Torch and a visible GPU")

    result = {"layer": 0, "expert_ids": [EXPERT_IDS], "seed": SEED, "torch_dtype": "bfloat16"}
    samples: dict[str, list[float]] = {}
    device = torch.device("cuda", 0)
    dtype = torch.bfloat16
    with torch.inference_mode(), open_qwen4_gguf(args.model) as checkpoint:
        weights = GGUFWeights(checkpoint, device, dtype)
        plan = qwen4_weight_plan(checkpoint.metadata, checkpoint.tensors)
        prefix = "model.layers.0.mlp.experts."
        gate = plan.parameters[prefix + "gate_up_proj"]
        down = plan.parameters[prefix + "down_proj"]
        parts = gate.parts + down.parts
        if any(checkpoint.tensors[part.tensor].type_id != 12 for part in parts):
            parser.error("layer 0 expert tensors must use Q4_K")
        slot_bytes = sum(part.shape[1] * checkpoint.tensors[part.tensor].row_bytes for part in parts)
        slots = PackedExpertCache(weights, len(EXPERT_IDS), slot_bytes, len(EXPERT_IDS))
        baseline = DiskExperts(0, weights, ExpertCache(64 << 20), gate, down)
        packed = DiskExperts(0, weights, ExpertCache(0), gate, down, slots)

        ids = torch.tensor([EXPERT_IDS], device=device)
        rng = torch.Generator().manual_seed(SEED)
        x = torch.randn((1, gate.shape[-1]), generator=rng).to(device=device, dtype=dtype)
        scores = torch.randn((1, len(EXPERT_IDS)), generator=rng).softmax(-1).to(device=device, dtype=dtype)
        expected, actual = baseline(x, ids, scores), packed(x, ids, scores)
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.015)
        difference = actual.float() - expected.float()
        result["max_absolute_error"] = difference.abs().max().item()
        result["rmse"] = difference.square().mean().sqrt().item()
        variants = [(baseline, "torch"), (packed, "packed")]
        if torch.cuda.get_device_properties(device).gcnArchName.split(":")[0] == "gfx1151":
            for mode in ("gate-up", "all"):
                module = DiskExperts(0, weights, ExpertCache(0), gate, down, slots, activation_bits=mode)
                difference = module(x, ids, scores).float() - actual.float()
                result[mode + "_error"] = {
                    "max_absolute": difference.abs().max().item(),
                    "rmse": difference.square().mean().sqrt().item(),
                }
                variants.append((module, mode))
        for module, name in variants:
            for _ in range(10):
                module(x, ids, scores)
            torch.cuda.synchronize()
            rows = []
            for _ in range(50):
                start = perf_counter_ns()
                module(x, ids, scores)
                torch.cuda.synchronize()
                rows.append((perf_counter_ns() - start) / 1000)
            samples[name] = rows

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**result, "samples_us": samples}, indent=2) + "\n")


if __name__ == "__main__":
    main()
