"""Compare the default paged runtime with Hugging Face on pinned BF16 Qwen."""

import argparse
import json
from pathlib import Path
import subprocess

import torch
from transformers import DynamicCache, GenerationConfig, Qwen2ForCausalLM

from run_baseline import exact_prompt
from mini_pd_engine.engine import append_prefill_chunk, finish_prefill, paged_decode_step
from mini_pd_engine.executor import SharedExecutor, TokenEvent
from mini_pd_engine.model import load_model
from mini_pd_engine.paged_attention import _decode_split, _merge_splits
from mini_pd_engine.paged_cache import DEFAULT_BLOCK_SIZE, BlockPool, PagedCache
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


def logit_comparison(base: torch.Tensor, actual: torch.Tensor, atol: float, rtol: float) -> dict:
    base, actual = base.detach().float().cpu().flatten(), actual.detach().float().cpu().flatten()
    finite = bool(torch.isfinite(base).all() and torch.isfinite(actual).all())
    if not finite:
        raise RuntimeError("non-finite logits in the comparison")
    delta = (base - actual).abs()
    return {
        "max_abs_error": float(delta.max()),
        "outside_m1_tolerance": int((delta > atol + rtol * base.abs()).sum()),
        "logit_count": base.numel(),
    }


@torch.inference_mode()
def forced_trace(
    model: Qwen2ForCausalLM, ids: torch.Tensor, continuation: list[int], atol: float, rtol: float,
) -> dict:
    """Compare the two Decode paths using the same next input at every step."""
    count = ids.shape[1]
    final_length = count + len(continuation)
    size = DEFAULT_BLOCK_SIZE
    config = model.config
    pool = BlockPool(
        capacity=(final_length + size - 1) // size, block_size=size,
        num_layers=config.num_hidden_layers, num_kv_heads=config.num_key_value_heads,
        head_dim=config.hidden_size // config.num_attention_heads, dtype=model.dtype, device=model.device,
    )
    reference = DynamicCache(config=config)
    paged = PagedCache(pool, final_length)
    steps = []
    try:
        for offset in range(0, count, 512):
            chunk = ids[:, offset : offset + 512]
            if offset + chunk.shape[1] == count:
                _, base = finish_prefill(model, chunk, reference, offset)
                _, actual = finish_prefill(model, chunk, paged, offset)
            else:
                append_prefill_chunk(model, chunk, reference, offset)
                append_prefill_chunk(model, chunk, paged, offset)
        steps.append(_forced_step(base, actual, count, None, atol, rtol))
        for offset, token in enumerate(continuation, start=count):
            step_input = ids.new_tensor([[token]])
            position = ids.new_tensor([offset])
            base = model(
                input_ids=step_input, attention_mask=ids.new_ones((1, offset + 1)),
                position_ids=position.unsqueeze(0), cache_position=position,
                past_key_values=reference, use_cache=True, logits_to_keep=1,
            ).logits[:, -1, :]
            _, actual = paged_decode_step(model, step_input, paged, offset)
            steps.append(_forced_step(base, actual, offset + 1, token, atol, rtol))
    finally:
        paged.close()
    if pool.free_blocks != pool.capacity:
        raise RuntimeError("forced request leaked KV pages")
    return {"prompt_ids": ids[0].tolist(), "forced_input_ids": continuation, "steps": steps}


def _forced_step(
    base: torch.Tensor, actual: torch.Tensor, length: int, token: int | None, atol: float, rtol: float,
) -> dict:
    row = logit_comparison(base, actual, atol, rtol)
    row.update(kv_length=length, supplied_token_id=token)
    for name, logits in (("reference", base), ("direct", actual)):
        scores = logits.detach().float().cpu().flatten()
        top, indices = scores.topk(5)
        row[name] = {
            "argmax": int(scores.argmax()),
            "top5_ids": indices.tolist(),
            "top5_scores": top.tolist(),
            "top2_margin": float(top[0] - top[1]),
            "space_logit": float(scores[220]),
            "eos_logit": float(scores[151645]),
        }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--forced", action="store_true", help="Also compare same-history near-tie and long-tail fixtures")
    parser.add_argument("--source-commit", help="Benchmark revision when Git is unavailable")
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
            steps.append(logit_comparison(base, actual, atol, rtol))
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
        "source_commit": args.source_commit or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True,
        ).strip(),
        "model_revision": MODEL_REVISION, "gpu": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "hip": torch.version.hip,
        "logits_atol": atol, "logits_rtol": rtol, "cases": cases,
        "kernel_resource_columns": ["vgprs", "spills", "shared_bytes", "warps"],
        "compiled_kernels": kernels,
    }
    if args.forced:
        count_ids = tokenizer("1 2 3 4 5 6 7 8 9 10", add_special_tokens=False).input_ids
        if len(count_ids) != 20:
            raise RuntimeError("the pinned near-tie fixture must contribute 20 tokens")
        report["forced"] = {}
        for length, continuation in ((128, count_ids), (512, count_ids), (3968, (count_ids * 7)[:127])):
            ids = torch.tensor([exact_prompt(tokenizer, length)[1]], dtype=torch.long, device=model.device)
            trace = forced_trace(model, ids, continuation, atol, rtol)
            report["forced"][str(length)] = trace
            last = trace["steps"][-1]
            print("forced", length, "KV length", last["kv_length"], "final argmax",
                  last["reference"]["argmax"], last["direct"]["argmax"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
