"""Benchmark real layer-0 Qwen4 linear projections and output vocabulary head."""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from time import perf_counter_ns

import torch
from torch.nn.functional import linear

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import GGUFWeights
from mini_pd_engine.qwen4_q8 import Q8Projection, load_q8_projection
from mini_pd_engine.qwen4_weights import materialize_weight, qwen4_weight_plan


def measure(call: Callable[[], torch.Tensor], rounds: int) -> list[float]:
    for _ in range(10):
        call()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = perf_counter_ns()
        call()
        torch.cuda.synchronize()
        samples.append((perf_counter_ns() - start) / 1000)
    return samples


def report(
    variants: dict[str, Callable[[], torch.Tensor]], rounds: int, *, top_k: bool = False,
) -> dict[str, object]:
    baseline = variants["torch"]()
    output: dict[str, object] = {}
    for name, call in variants.items():
        actual = call()
        diff = (baseline.float() - actual.float()).abs()
        values = {
            "max_abs_error": diff.max().item(),
            "rmse": diff.square().mean().sqrt().item(),
            "samples_us": measure(call, rounds),
        }
        if top_k:
            values["top10_overlap"] = len(set(baseline.topk(10).indices.flatten().tolist())
                                          & set(actual.topk(10).indices.flatten().tolist()))
            values["greedy_match"] = torch.equal(baseline.argmax(dim=-1), actual.argmax(dim=-1))
        output[name] = values
    return output


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=30)
    args = parser.parse_args()
    if args.rounds < 1 or not torch.version.hip or not torch.cuda.is_available():
        parser.error("use positive rounds with a visible HIP device")

    device = torch.device("cuda", 0)
    dtype = torch.bfloat16
    seed = 20261211
    rng = torch.Generator().manual_seed(seed)
    with open_qwen4_gguf(args.model) as checkpoint:
        plan = qwen4_weight_plan(checkpoint.metadata, checkpoint.tensors).parameters
        weights = GGUFWeights(checkpoint, device, dtype)

        def dense(name: str) -> torch.Tensor:
            return materialize_weight(plan[name], weights.read).to(dtype)

        def packed(name: str) -> Q8Projection:
            spec = plan[name]
            return load_q8_projection(spec, checkpoint.tensors[spec.parts[0].tensor], weights.read_packed, device)

        prefix = "model.layers.0.linear_attn."
        qkv_name, z_name, out_name = (prefix + name + ".weight" for name in ("in_proj_qkv", "in_proj_z", "out_proj"))
        qkv, z, out = dense(qkv_name), dense(z_name), dense(out_name)
        qkv_q8, z_q8, out_q8 = packed(qkv_name), packed(z_name), packed(out_name)
        x = torch.randn((1, qkv.shape[1]), generator=rng).to(device=device, dtype=dtype)
        x_out = torch.randn((1, out.shape[1]), generator=rng).to(device=device, dtype=dtype)
        joined = torch.cat((qkv, z))
        joined_q8 = Q8Projection(torch.cat((qkv_q8.codes, z_q8.codes)), torch.cat((qkv_q8.scales, z_q8.scales)))
        result = {
            "seed": seed, "gpu": torch.cuda.get_device_name(device),
            "gdn_layer_0_qkv_z": report({
                "torch": lambda: torch.cat((linear(x, qkv), linear(x, z)), dim=-1),
                "joined_bf16": lambda: linear(x, joined),
                "separate_q8": lambda: torch.cat((qkv_q8(x), z_q8(x)), dim=-1),
                "joined_q8": lambda: joined_q8(x),
            }, args.rounds),
            "gdn_layer_0_out": report({"torch": lambda: linear(x_out, out), "q8": lambda: out_q8(x_out)}, args.rounds),
        }
        head, head_q8 = dense("lm_head.weight"), packed("lm_head.weight")
        result["lm_head"] = report({"torch": lambda: linear(x, head), "q8": lambda: head_q8(x)}, args.rounds, top_k=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
