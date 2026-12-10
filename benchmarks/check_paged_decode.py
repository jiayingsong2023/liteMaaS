"""Compare the default paged runtime with Hugging Face on pinned BF16 Qwen."""

import argparse
import json
from pathlib import Path
import subprocess

import torch
from transformers import GenerationConfig, Qwen2ForCausalLM

from run_baseline import exact_prompt
from mini_pd_engine.executor import SharedExecutor, TokenEvent
from mini_pd_engine.model import load_model
from mini_pd_engine.paged_attention import _decode_split, _merge_splits
from mini_pd_engine.tokenizer import MODEL_REVISION


def run(model: Qwen2ForCausalLM, ids: torch.Tensor, limit: int) -> tuple[list[TokenEvent], list[torch.Tensor]]:
    executor = SharedExecutor(
        model, cache_budget_bytes=128 * 1024**2,
        prefill_chunk_tokens=512, token_budget=512,
    )
    logits: list[torch.Tensor] = []
    executor.submit(
        ids, max_new_tokens=limit, eos_token_ids=model.generation_config.eos_token_id,
        on_logits=lambda _, row: logits.append(row.detach().float().cpu()),
    )
    events = list(iter(executor.step, None))
    stats = executor.stats()
    if (stats.paged_decode_steps != len(events) - 1
            or stats.active_requests or stats.active_caches or stats.reserved_kv_bytes):
        raise RuntimeError(f"unexpected Decode or resource counters: {stats}")
    return events, logits


def reference(
    model: Qwen2ForCausalLM, ids: torch.Tensor, limit: int,
) -> tuple[list[int], str, list[torch.Tensor]]:
    config = model.generation_config
    eos = tuple(config.eos_token_id)
    result = model.generate(
        ids, attention_mask=torch.ones_like(ids),
        generation_config=GenerationConfig(
            do_sample=False, num_beams=1, repetition_penalty=1.0, max_new_tokens=limit,
            eos_token_id=list(eos), bos_token_id=config.bos_token_id, pad_token_id=config.pad_token_id,
            return_dict_in_generate=True, output_logits=True,
        ),
    )
    tokens = result.sequences[0, ids.shape[1]:].tolist()
    return tokens, "stop" if tokens[-1] in eos else "length", [row.detach().float().cpu() for row in result.logits]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model, tokenizer = load_model(args.model_dir, "rocm")
    cases = {}
    atol = rtol = 0.01  # The existing M1 elementwise BF16 comparison.
    for length, limit in ((128, 32), (512, 32), (1024, 32), (3968, 16)):
        ids = torch.tensor([exact_prompt(tokenizer, length)[1]], dtype=torch.long, device=model.device)
        ref_ids, ref_finish, reference_logits = reference(model, ids, limit)
        direct, direct_logits = run(model, ids, limit)
        steps = []
        for base, actual, ref_token, event in zip(reference_logits, direct_logits, ref_ids, direct):
            difference = (base - actual).abs()
            steps.append({
                "max_abs_error": float(difference.max()),
                "outside_m1_tolerance": int((difference > atol + rtol * base.abs()).sum()),
                "logit_count": base.numel(),
            })
            if ref_token != event.token_id:
                break
        direct_ids = [event.token_id for event in direct]
        key = f"{length}+{limit}"
        cases[key] = {
            "reference_tokens": ref_ids, "direct_tokens": direct_ids,
            "reference_finish": ref_finish, "direct_finish": direct[-1].finish_reason,
            "steps": steps,
        }
        print(key, "greedy parity", ref_ids == direct_ids, "max logit error",
              max(step["max_abs_error"] for step in steps), flush=True)

    device = torch.cuda.current_device()
    kernels = {
        fn.__name__: sorted({
            (kernel.n_regs, kernel.n_spills, kernel.metadata.shared, kernel.metadata.num_warps)
            for kernel in fn.device_caches[device][0].values()
        })
        for fn in (_decode_split, _merge_splits)
    }
    report = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "model_revision": MODEL_REVISION, "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "hip": torch.version.hip,
        "logits_atol": atol, "logits_rtol": rtol, "cases": cases,
        "kernel_resource_columns": ["vgprs", "spills", "shared_bytes", "warps"],
        "compiled_kernels": kernels,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
