"""Compare M1 generation with HF on the pinned Qwen2.5-0.5B-Instruct weights."""

import argparse
import json
import math
import platform
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import GenerationConfig, PreTrainedModel, PreTrainedTokenizerBase

from mini_pd_engine.engine import generate
from mini_pd_engine.model import MODEL_REVISION, encode_prompt, load_model

PROMPTS = (
    "Hello",
    "What is 7 plus 5? Answer with the number only.",
)
MAX_NEW_TOKENS = 16
# Elementwise criterion: abs(engine - hf) <= atol + rtol * abs(hf).
TOLERANCES = {
    torch.float32: (1e-5, 1e-5),
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1e-2, 1e-2),
}


def compare_logits(actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float) -> dict[str, Any]:
    actual = actual.detach().float().cpu()
    expected = expected.detach().float().cpu()
    if actual.shape != expected.shape:
        raise ValueError(f"logits shape mismatch: {actual.shape} != {expected.shape}")
    error = (actual - expected).abs()
    relative = error / expected.abs().clamp_min(torch.finfo(torch.float32).eps)
    max_abs, max_rel = error.max().item(), relative.max().item()
    return {
        "max_abs": max_abs if math.isfinite(max_abs) else None,
        "max_rel": max_rel if math.isfinite(max_rel) else None,
        "passed": bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()
                       and torch.allclose(actual, expected, rtol=rtol, atol=atol)),
    }


@torch.inference_mode()
def check_prompt(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    config: GenerationConfig,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    device = model.device
    inputs = encode_prompt(tokenizer, prompt, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    reference = model.generate(
        input_ids=inputs,
        attention_mask=torch.ones_like(inputs),
        generation_config=config,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    expected_ids = reference.sequences[0, inputs.shape[1]:].tolist()
    if len(reference.logits) != len(expected_ids):
        raise RuntimeError("HF returned different counts of generated tokens and raw logits")
    eos_ids = config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    steps: list[dict[str, Any]] = []

    def record_logits(index: int, logits: torch.Tensor) -> None:
        step = len(steps)
        detail = {"engine_index": index, "token_position": step + 1}
        if step < len(reference.logits):
            detail.update(compare_logits(logits, reference.logits[step], rtol, atol))
        else:
            detail.update({"passed": False, "max_abs": None, "max_rel": None})
        steps.append(detail)

    result = generate(
        model,
        inputs,
        max_new_tokens=config.max_new_tokens,
        eos_token_ids=tuple(eos_ids),
        on_logits=record_logits,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    token_ids_match = list(result.token_ids) == expected_ids
    expected_reason = "stop" if expected_ids[-1] in eos_ids else "length"
    return {
        "prompt": prompt,
        "input_ids": inputs[0].tolist(),
        "engine_token_ids": list(result.token_ids),
        "hf_token_ids": expected_ids,
        "token_ids_match": token_ids_match,
        "engine_finish_reason": result.finish_reason,
        "hf_finish_reason": expected_reason,
        "raw_logits": steps,
        "passed": token_ids_match and result.finish_reason == expected_reason
                  and len(steps) == len(expected_ids) and all(s["passed"] for s in steps),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", help="Local copy of the pinned pretrained snapshot")
    parser.add_argument("--device", choices=("cpu", "rocm"), default="rocm")
    parser.add_argument("--output", required=True, type=Path, help="Path to the JSON report")
    args = parser.parse_args()
    report: dict[str, Any] = {
        "passed": False,
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "requested_model_revision": MODEL_REVISION,
        "model_dir": args.model_dir,
        "requested_device": args.device,
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": str(torch.__version__),
            "transformers": transformers.__version__,
            "hip": torch.version.hip,
        },
        "prompts": [],
    }
    try:
        model, tokenizer = load_model(args.model_dir, args.device)
        model.eval()
        device = model.device
        report["model_revision"] = MODEL_REVISION
        report["loaded_from"] = str(model.config.name_or_path)
        report["device"] = str(device)
        report["dtype"] = str(model.dtype)
        if args.device == "rocm":
            if device.type != "cuda" or not torch.version.hip:
                raise RuntimeError(f"ROCm verification requires a HIP device, got {device}")
            props = torch.cuda.get_device_properties(device)
            report["gpu"] = {
                "name": props.name,
                "architecture": getattr(props, "gcnArchName", None),
                "total_memory_bytes": props.total_memory,
            }
        elif device.type != "cpu":
            raise RuntimeError(f"CPU verification requested, model loaded on {device}")

        original = model.generation_config
        selected = GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0,
            temperature=1.0, top_p=1.0, top_k=50,
            bos_token_id=original.bos_token_id, pad_token_id=original.pad_token_id,
            eos_token_id=original.eos_token_id, max_new_tokens=MAX_NEW_TOKENS,
            use_cache=True, return_dict_in_generate=True, output_logits=True,
        )
        # Record HF's resolved defaults for the exact installed Transformers build.
        config, _ = model._prepare_generation_config(selected)
        report["generation_config"] = json.loads(config.to_json_string(use_diff=False))
        rtol, atol = TOLERANCES[model.dtype]
        report["raw_logits_tolerance"] = {
            "rtol": rtol, "atol": atol,
            "relative_denominator_floor": torch.finfo(torch.float32).eps,
        }
        for prompt in PROMPTS:
            report["prompts"].append(check_prompt(model, tokenizer, prompt, config, rtol, atol))
        report["passed"] = all(item["passed"] for item in report["prompts"])
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'} {args.output}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
