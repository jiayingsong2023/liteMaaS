"""Measure Qwen4 Decode latency and expert-cache residency at a fixed budget."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import ReferenceModel, generate, load_reference
from run_qwen4_comparison import PROMPTS, get_llama, sample_memory


@torch.inference_mode()
def trace_decode(model: ReferenceModel, prompt: list[int], path: Path) -> None:
    """Capture one warmed Decode step after the uninstrumented trials."""
    ids = torch.tensor([prompt], device=model.weights.device)
    first = model.model(input_ids=ids, use_cache=True, logits_to_keep=1)
    cache = getattr(first, "cache", None)
    if cache is None:
        cache = first.past_key_values
    qsa_args = {"qsa_unpadded": True} if model.qsa_decode else {}
    next_id = first.logits[:, -1].argmax(dim=-1, keepdim=True)
    if model.segments is not None:
        model.segments.begin_request(cache)
    torch.cuda.synchronize()
    with ExitStack() as hooks:
        for name, module in model.model.named_modules():
            group = name.rsplit(".", 1)[-1]
            if group not in {"experts", "linear_attn", "self_attn", "ngram_embedding", "lm_head"}:
                continue
            scopes = ExitStack()
            hooks.callback(scopes.close)

            def enter(*_: object, label: str = group, stack: ExitStack = scopes) -> None:
                stack.enter_context(torch.profiler.record_function(label))

            def leave(*_: object, stack: ExitStack = scopes) -> None:
                stack.close()

            hooks.callback(module.register_forward_pre_hook(enter).remove)
            hooks.callback(module.register_forward_hook(leave, always_call=True).remove)
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities) as profile:
            with torch.profiler.record_function("qwen4_decode"):
                if model.segments is not None:
                    model.segments.step(next_id, cache, len(prompt), qsa_unpadded=model.qsa_decode is not None)
                else:
                    model.model(input_ids=next_id, cache=cache, use_cache=True, logits_to_keep=1, **qsa_args)
                torch.cuda.synchronize()
    path.parent.mkdir(parents=True, exist_ok=True)
    profile.export_chrome_trace(str(path))
    relevant = {"experts", "linear_attn", "self_attn", "ngram_embedding", "lm_head", "qwen4_decode"}
    rows = {
        event.key: {"calls": event.count, "cpu_total_us": event.cpu_time_total}
        for event in profile.key_averages()
        if event.key in relevant and event.device_type == torch.autograd.DeviceType.CPU
    }
    path.with_suffix(".summary.json").write_text(json.dumps(rows, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vram-file", required=True, type=Path)
    parser.add_argument("--llama-server", type=Path, help="Benchmark the pinned llama.cpp server")
    parser.add_argument("--port", type=int, default=18772)
    parser.add_argument("--expert-cache-mib", type=int, default=4096)
    parser.add_argument("--packed-expert-decode", action="store_true")
    parser.add_argument("--q8-projections", choices=("gdn", "head", "all"))
    parser.add_argument("--fused-gdn-decode", action="store_true")
    parser.add_argument("--qsa-decode", choices=("indexed", "indexed-q8"))
    parser.add_argument("--resident-expert-routing", choices=("cpu", "gpu"))
    parser.add_argument("--q8-shared-experts", action="store_true")
    parser.add_argument("--graph-decode-blocks", action="store_true")
    parser.add_argument("--decode-segments", choices=("eager", "graph"))
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--output-tokens", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup-rounds", type=int, default=0)
    parser.add_argument("--replay-ids", help="Comma-separated input IDs for the Decode steps")
    parser.add_argument("--trace-decode", type=Path)
    args = parser.parse_args()
    if args.output_tokens < 2 or args.rounds < 1 or args.warmup_rounds < 0:
        parser.error("use at least two output tokens, one measured round and nonnegative warmup rounds")
    if not 1 <= args.prompt_tokens <= 4096 - args.output_tokens:
        parser.error("prompt and output must fit the 4096-token context")
    original = PROMPTS[-1]
    repeats = (args.prompt_tokens + len(original) - 1) // len(original)
    prompt = list((original * repeats)[:args.prompt_tokens])
    replay = [int(token) for token in args.replay_ids.split(",")] if args.replay_ids is not None else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.llama_server:
        if replay is not None:
            parser.error("llama.cpp completion timing uses greedy generation")
        report = get_llama(args, prompts=(tuple(prompt),), output_tokens=args.output_tokens,
                           warmup_rounds=args.warmup_rounds)
        report["warmup_rounds"] = args.warmup_rounds
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        return
    if args.config is None:
        parser.error("--config is required for the native runner")
    if not torch.version.hip or not torch.cuda.is_available():
        parser.error("the benchmark requires HIP Torch and a visible GPU")
    device = torch.device("cuda", 0)
    trials = []
    with open_qwen4_gguf(args.model) as checkpoint:
        with sample_memory(args.vram_file) as memory:
            start = perf_counter_ns()
            model = load_reference(
                checkpoint, args.config, device, args.expert_cache_mib, packed_decode=args.packed_expert_decode,
                q8_projections=args.q8_projections, fused_gdn=args.fused_gdn_decode, qsa_decode=args.qsa_decode,
                resident_routing=args.resident_expert_routing, q8_shared_experts=args.q8_shared_experts,
                graph_decode_blocks=args.graph_decode_blocks, decode_segments=args.decode_segments,
            )
            torch.cuda.synchronize()
            load_ns = perf_counter_ns() - start
            for _ in range(args.warmup_rounds):
                generate(model, prompt, args.output_tokens, ignore_eos=True, replay_ids=replay)
            for _ in range(args.rounds):
                trial = generate(
                    model, prompt, args.output_tokens, ignore_eos=True, phase_stats=True, replay_ids=replay,
                )
                timestamps = trial["token_ns"]
                intervals = [last - first for first, last in zip(timestamps, timestamps[1:])]
                trial["decode_tok_s"] = len(intervals) * 1e9 / sum(intervals)
                trial["decode_median_ms"] = median(intervals) / 1e6
                trial["decode_p95_ms"] = sorted(intervals)[(95 * len(intervals) - 1) // 100] / 1e6
                trials.append(trial)
        if args.trace_decode:
            trace_decode(model, prompt, args.trace_decode)
    report = {
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "expert_cache_mib": args.expert_cache_mib,
        "packed_expert_decode": args.packed_expert_decode or args.resident_expert_routing is not None,
        "q8_projections": args.q8_projections,
        "fused_gdn_decode": args.fused_gdn_decode,
        "qsa_decode": args.qsa_decode,
        "warmup_rounds": args.warmup_rounds,
        "resident_expert_routing": args.resident_expert_routing,
        "q8_shared_experts": args.q8_shared_experts,
        "graph_decode_blocks": args.graph_decode_blocks,
        "expert_storage_bytes": model.experts.bytes,
        "decode_segments": args.decode_segments,
        "segment_graph_replays": model.segments.replays if model.segments else 0,
        "load_ns": load_ns,
        "trials": trials,
        "memory": memory,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
