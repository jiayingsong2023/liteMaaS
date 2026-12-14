"""Measure Qwen4 Decode latency and expert-cache residency at a fixed budget."""

import argparse
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from copy import copy, deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

import torch

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import (
    DiskExperts, ReferenceModel, configure_qwen4_blas, gdn_q8_cache_projections, generate, load_reference, prefill_prompt,
)
from mini_pd_engine.qwen4_gdn import SingleTokenGatedDeltaNet
from mini_pd_engine import qwen4_hyper as hyper
from run_qwen4_comparison import PROMPTS, get_llama, sample_memory


PREFILL_STAGES = ("experts", "qsa", "split", "grouped", "gdn", "hc", "hc-flow")


def prefill_stages(comparison: str, enabled: bool) -> tuple[str, ...]:
    """Each A/B keeps earlier optimizations fixed and disables all later ones."""
    return PREFILL_STAGES[:PREFILL_STAGES.index(comparison) + int(enabled)]


def llama_history(report: Path, prompt: list[int], output_tokens: int) -> list[int]:
    """Read the input IDs for the Decode steps of a stable llama.cpp run."""
    rows = json.loads(report.read_text())["rows"]
    if not rows or any(row["input_ids"] != prompt for row in rows):
        raise ValueError("llama.cpp trials must use the same prompt as the native runner")
    ids = rows[0]["output_ids"]
    if (len(ids) != output_tokens or any(type(token) is not int or token < 0 for token in ids)
            or any(row["output_ids"] != ids for row in rows)):
        raise ValueError("expected stable llama.cpp outputs of the requested length")
    return ids[:-1]


@contextmanager
def capture_logits(enabled: bool) -> Iterator[dict[str, int | str]]:
    """Digest the final target logits for every committed Decode position, outside timing."""
    from mini_pd_engine.qwen4_graph import SegmentedDecode

    result: dict[str, int | str] = {}
    if not enabled:
        yield result
        return
    step = SegmentedDecode.step
    rows: dict[int, torch.Tensor] = {}

    def collect(
        self: SegmentedDecode, ids: torch.Tensor, cache: Any, position: int, **kwargs: Any,
    ) -> torch.Tensor:
        logits = step(self, ids, cache, position, **kwargs)
        for offset, row in enumerate(logits[0]):
            rows[position + offset] = row.clone()
        return logits

    with patch.object(SegmentedDecode, "step", collect):
        yield result
    digest = sha256()
    for position in sorted(rows):
        digest.update(rows[position].view(torch.uint8).cpu().numpy().tobytes())
    result.update(rows=len(rows), sha256=digest.hexdigest())


@contextmanager
def capture_prefill() -> Iterator[dict[str, Any]]:
    """Hash Prefill outputs before Decode mutates the cache, outside timed requests."""
    from profile_qwen4_breakdown import snapshot
    from mini_pd_engine import qwen4, qwen4_qsa

    result: dict[str, Any] = {}
    prefill = qwen4.prefill_prompt
    attention = qwen4_qsa.indexed_prefill_attention
    index_hash = sha256()
    calls = 0

    def raw(tensor: torch.Tensor) -> bytes:
        return tensor.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()

    def record_indices(
        query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, indices: torch.Tensor, *args: Any, **kwargs: Any,
    ) -> torch.Tensor:
        nonlocal calls
        calls += 1
        index_hash.update(raw(indices))
        return attention(query, key, value, indices, *args, **kwargs)

    def record(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, Any]:
        logits, cache = prefill(*args, **kwargs)
        result.update(snapshot(logits, cache))
        result["prefill_qsa"] = {"calls": calls, "sha256": index_hash.hexdigest()}
        return logits, cache

    with patch.object(qwen4, "prefill_prompt", record), patch.object(qwen4_qsa, "indexed_prefill_attention", record_indices):
        yield result


@contextmanager
def audit_hc_norm(expected: int) -> Iterator[None]:
    """Compare every fused BF16 activation against Torch outside timed trials."""
    original = hyper.HyperPrefillNorm._fused
    differences: list[torch.Tensor] = []

    def checked(module: hyper.HyperPrefillNorm, x: torch.Tensor) -> torch.Tensor:
        actual = original(module, x)
        reference = module.reference(x)
        differences.append((actual.view(torch.int16) != reference.view(torch.int16)).sum())
        return actual

    with patch.object(hyper.HyperPrefillNorm, "_fused", checked):
        yield
    if not differences or len(differences) != expected:
        raise RuntimeError(f"expected {expected} HC norm calls, observed {len(differences)}")
    mismatched = torch.stack(differences).sum().item()
    if mismatched:
        raise RuntimeError(f"HC normalization changed {mismatched} BF16 elements")


@contextmanager
def audit_hc_flow(mix_calls: int, inject_calls: int) -> Iterator[None]:
    """Check every fused output before it feeds a block or the next residual stage."""
    mix, inject = hyper._launch_mix, hyper._launch_inject
    differences: list[torch.Tensor] = []
    mixes = 0

    def checked_mix(norm: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        nonlocal mixes
        actual = mix(norm, scores)
        expected = (torch.sigmoid(scores) * norm).unflatten(-1, (4, 2048)).mean(-2)
        differences.append((actual.view(torch.int16) != expected.view(torch.int16)).sum())
        mixes += 1
        return actual

    def checked_inject(block: torch.Tensor, residual: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        actual = inject(block, residual, weights)
        expected = residual + (block.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)
        differences.append((actual.view(torch.int16) != expected.view(torch.int16)).sum())
        return actual

    with patch.object(hyper, "_launch_mix", checked_mix), patch.object(hyper, "_launch_inject", checked_inject):
        yield
    calls = mixes, len(differences) - mixes
    if not all(calls) or calls != (mix_calls, inject_calls):
        raise RuntimeError(f"expected HC mix/inject {(mix_calls, inject_calls)}, observed {calls}")
    mismatched = torch.stack(differences).sum().item()
    if mismatched:
        raise RuntimeError(f"HC mix/inject changed {mismatched} BF16 elements")


def audit_drafts(expected: list[int]) -> Callable[[list[int], int], list[int]]:
    """Correctness only. Inject a mismatch in each slot and at each group alignment."""
    def propose(output: list[int], width: int) -> list[int]:
        start = len(output)
        if start < 12:
            return []
        draft = expected[start:start + width - 1]
        if start < 120:
            trial, pause = divmod(start - 12, 9)
            if pause:
                return []
            draft[trial % 3] ^= 1
        return draft

    return propose


@torch.inference_mode()
def trace_decode(
    model: ReferenceModel, prompt: list[int], path: Path, output_tokens: int, prefill_chunk_tokens: int | None,
) -> None:
    """Capture one warmed Decode step after the uninstrumented trials."""
    ids = torch.tensor([prompt], device=model.weights.device)
    logits, cache = prefill_prompt(model, ids, prefill_chunk_tokens)
    qsa_args = {"qsa_unpadded": True} if model.qsa_decode else {}
    next_id = logits[:, -1].argmax(dim=-1, keepdim=True)
    segments = model.segments
    if model.short_segments is not None and len(prompt) + output_tokens <= model.short_segments.short.capacity:
        segments = model.short_segments
    reservation = {}
    if segments is not None:
        segments.begin_request(cache)
        if segments.short is None:
            from mini_pd_engine.qwen4_qsa import QSAIndexWorkspace, ReservedQSAKV

            capacity = len(prompt) + output_tokens - 1
            if model.reserve_qsa_kv:
                reservation["qsa_decode_kv"] = ReservedQSAKV(capacity)
            if model.optimize_qsa_index:
                reservation["qsa_index_workspace"] = QSAIndexWorkspace(capacity)
    history = prompt + [int(next_id.item())] if model.host_ple else None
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
                if segments is not None:
                    segments.step(
                        next_id, cache, len(prompt), qsa_unpadded=model.qsa_decode is not None, ple_history=history,
                        **reservation,
                    )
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
    parser.add_argument(
        "--blas-policy", choices=("rocblas", "inherit"), default="rocblas",
        help="Select rocBLAS at startup on ROCm or inherit PyTorch's policy",
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--vram-file", required=True, type=Path)
    parser.add_argument("--llama-server", type=Path, help="Benchmark the pinned llama.cpp server")
    parser.add_argument("--port", type=int, default=18772)
    parser.add_argument("--expert-cache-mib", type=int, default=4096)
    parser.add_argument("--packed-expert-decode", action="store_true")
    parser.add_argument("--packed-expert-prefill", action="store_true")
    parser.add_argument("--indexed-qsa-prefill", action="store_true")
    parser.add_argument("--q8-projections", choices=("gdn", "head", "all"))
    parser.add_argument("--fused-gdn-decode", action="store_true")
    parser.add_argument("--fused-gdn-prefill", action="store_true")
    parser.add_argument(
        "--gdn-prefill-scan", choices=("reference", "paired-updates", "paired-updates-graph"),
        default="reference",
    )
    parser.add_argument("--fused-q8-prefill-dequant", action="store_true")
    parser.add_argument("--qsa-decode", choices=("indexed", "indexed-q8"))
    parser.add_argument("--reserve-qsa-kv", action="store_true")
    parser.add_argument("--compare-reserved-qsa-kv", action="store_true", help="Compare append against concatenation in alternating pairs")
    parser.add_argument("--qsa-shared-q8", action="store_true")
    parser.add_argument("--compare-qsa-shared-q8", action="store_true", help="Compare shared and separate QSA quantization")
    parser.add_argument("--profile-qsa-steps", type=int, default=0, help="Profile the final Decode steps in separate requests")
    parser.add_argument("--profile-qsa-index-details", action="store_true", help="Time the direct QSA index stages")
    parser.add_argument("--profile-eager-gdn-steps", type=int, default=0, help="Time GDN and routed experts in the final eager steps")
    parser.add_argument("--resident-expert-routing", choices=("cpu", "gpu"))
    parser.add_argument("--q8-shared-experts", action="store_true")
    parser.add_argument("--graph-decode-blocks", action="store_true")
    parser.add_argument("--decode-segments", choices=("eager", "graph"))
    parser.add_argument("--expert-activation", choices=("bf16", "gate-up", "all"), default="bf16")
    parser.add_argument("--tune-expert-rows", action="store_true")
    parser.add_argument("--fuse-gdn-output-norm", action="store_true")
    parser.add_argument("--compare-projection-kernels", choices=("expert-rows", "gdn-output-norm", "both"))
    parser.add_argument("--fused-hyper-connection", action="store_true")
    parser.add_argument("--integer-q8-projections", action="store_true")
    parser.add_argument("--gdn-q8-global-cache", action="store_true", help="Use the .cg hint for grouped GDN weights")
    parser.add_argument("--compare-gdn-q8-cache", action="store_true", help="Compare the GDN weight cache hint in alternating pairs")
    parser.add_argument("--sparse-qsa-graph", action="store_true")
    parser.add_argument("--compare-sparse-qsa-graph", action="store_true")
    parser.add_argument("--compare-scalar-kernels", nargs="?", choices=("wave", "state", "traffic", "all"), const="all",
                        help="Compare wave Q8/MoE, GDN/QSA state, attention output and residual fusion, or all three")
    parser.add_argument("--compare-verify-tokens", type=int, choices=(4,))
    parser.add_argument("--compare-prefill", nargs="?", const="experts", choices=PREFILL_STAGES,
                        help="Compare expert pairs, QSA indexing, KV splits, grouped Q4_K, GDN, HC norm or HC mix/inject with bitwise audits")
    parser.add_argument("--reuse-prefill", action="store_true", help="Clone one Prefill cache per Decode trial. TTFT is invalid.")
    parser.add_argument("--short-qsa-graph", action="store_true")
    parser.add_argument("--fused-gdn-conv", action="store_true")
    parser.add_argument("--direct-qsa-index", action="store_true")
    parser.add_argument("--optimize-qsa-index", action="store_true", help="Reuse FP32 index history and fuse KV index expansion")
    parser.add_argument("--compare-qsa-index", action="store_true", help="Compare QSA index optimization and verify ordered KV selections")
    parser.add_argument("--joined-quantized-projections", action="store_true")
    parser.add_argument("--host-ple", action="store_true")
    parser.add_argument("--bf16-hyper-gemv", action="store_true")
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--prompt-seed", type=int, help="Generate varied prompt IDs from the ordinary vocabulary")
    parser.add_argument("--context-tokens", type=int, default=4096)
    parser.add_argument("--prefill-chunk-tokens", type=int)
    parser.add_argument("--output-tokens", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup-rounds", type=int, default=0)
    parser.add_argument("--replay-ids", help="Comma-separated input IDs for the Decode steps")
    parser.add_argument("--compare-llama-history", type=Path,
                        help="Pair native greedy Decode with teacher forcing from a llama.cpp benchmark JSON")
    parser.add_argument("--trace-decode", type=Path)
    parser.add_argument("--profile-prefill", type=Path, metavar="AUDITED_JSON",
                        help="Profile full optimized Prefill against archived logits, cache and QSA indices")
    parser.add_argument("--profile-lazy-events", action="store_true",
                        help="Reproduce on-demand Python marker allocation during --profile-prefill")
    parser.add_argument("--profile-gdn-prefill", action="store_true", help="Compare GDN HIP event intervals without Decode")
    parser.add_argument("--profile-projection-traffic", action="store_true",
                        help="Run only isolated attention and resident MoE sweeps with synthetic activations")
    args = parser.parse_args()
    if args.output_tokens < 2 or args.rounds < 1 or args.warmup_rounds < 0:
        parser.error("use at least two output tokens, one measured round and nonnegative warmup rounds")
    if not 1 <= args.prompt_tokens <= args.context_tokens - args.output_tokens:
        parser.error("prompt and output must fit the requested context")
    if args.prefill_chunk_tokens is not None and args.prefill_chunk_tokens < 1:
        parser.error("Prefill chunk must be positive")
    if (args.reserve_qsa_kv or args.compare_reserved_qsa_kv) and not (args.qsa_decode and args.decode_segments):
        parser.error("QSA KV reservation requires indexed and segmented Decode")
    sparse = args.sparse_qsa_graph or args.compare_sparse_qsa_graph
    if sparse and args.blas_policy != "rocblas":
        parser.error("sparse graphs require the validated rocBLAS policy")
    if args.compare_verify_tokens and not args.sparse_qsa_graph:
        parser.error("verification requires --sparse-qsa-graph")
    if args.compare_scalar_kernels and not (args.sparse_qsa_graph and args.integer_q8_projections):
        parser.error("scalar kernel comparison requires sparse graphs and integer Q8 projections")
    candidates = prefill_stages(args.compare_prefill, True) if args.compare_prefill else ()
    require_qsa = args.compare_prefill in ("qsa", "split", "hc", "hc-flow")
    if require_qsa and not args.indexed_qsa_prefill:
        parser.error("QSA Prefill comparison requires --indexed-qsa-prefill")
    if args.compare_prefill and (
        not args.sparse_qsa_graph or not args.packed_expert_prefill or args.reuse_prefill
        or args.profile_qsa_steps or args.prefill_chunk_tokens is None or not 2 <= args.prefill_chunk_tokens <= 2048
    ):
        parser.error("Prefill comparison requires fresh packed sparse requests with 2..2048-token chunks")
    if args.compare_llama_history and (not args.sparse_qsa_graph or args.profile_qsa_steps):
        parser.error("history comparison requires native sparse graphs without stage profiling")
    if args.reuse_prefill and not (args.compare_sparse_qsa_graph or args.compare_verify_tokens
                                  or args.compare_scalar_kernels or args.compare_llama_history):
        parser.error("Prefill reuse is for sparse graph comparisons only")
    if sparse and (args.llama_server or args.trace_decode or args.profile_eager_gdn_steps
                   or args.compare_projection_kernels or args.compare_gdn_q8_cache or args.compare_qsa_shared_q8
                   or args.compare_reserved_qsa_kv or args.compare_qsa_index):
        parser.error("sparse graph experiments require native graph Decode without other comparisons or tracing")
    optimize_index = args.optimize_qsa_index or args.compare_qsa_index
    compare_rows = args.compare_projection_kernels in ("expert-rows", "both")
    compare_norm = args.compare_projection_kernels in ("gdn-output-norm", "both")
    if optimize_index and not (args.qsa_decode and args.direct_qsa_index and args.decode_segments):
        parser.error("QSA index optimization requires direct indexing and segmented Decode")
    if args.llama_server and (args.reserve_qsa_kv or args.compare_reserved_qsa_kv or args.profile_qsa_steps
                              or args.qsa_shared_q8 or args.compare_qsa_shared_q8
                              or args.gdn_q8_global_cache or args.compare_gdn_q8_cache or optimize_index
                              or args.tune_expert_rows or args.fuse_gdn_output_norm or args.compare_projection_kernels):
        parser.error("Decode experiments and profiling apply to the native runner")
    comparisons = (
        args.compare_reserved_qsa_kv, args.compare_qsa_shared_q8, args.compare_gdn_q8_cache, args.compare_qsa_index,
        bool(args.compare_projection_kernels), args.compare_sparse_qsa_graph, bool(args.compare_verify_tokens),
        bool(args.compare_scalar_kernels), bool(args.compare_llama_history), bool(args.compare_prefill),
    )
    comparison = any(comparisons)
    if args.profile_lazy_events and not args.profile_prefill:
        parser.error("--profile-lazy-events requires --profile-prefill")
    if args.profile_prefill and (
        comparison or args.profile_projection_traffic or args.profile_qsa_steps or args.profile_gdn_prefill
        or args.replay_ids or args.llama_server or not args.indexed_qsa_prefill or not args.fused_hyper_connection
        or args.prefill_chunk_tokens != 2048 or not args.fused_q8_prefill_dequant or not args.sparse_qsa_graph
        or not args.packed_expert_prefill or args.gdn_prefill_scan != "paired-updates-graph"
    ):
        parser.error("full Prefill profiling requires the optimized 2048-token sparse graph configuration")
    if args.profile_gdn_prefill and (
        comparison or args.profile_projection_traffic or args.profile_qsa_steps or args.replay_ids or args.llama_server
        or args.prefill_chunk_tokens != 2048 or args.prompt_tokens < 2048 or args.gdn_prefill_scan != "paired-updates-graph"
    ):
        parser.error("GDN profiling requires 2048-token native scan graphs without other comparisons or replay")
    if args.profile_projection_traffic and (
        comparison or args.profile_qsa_steps or args.replay_ids or not args.sparse_qsa_graph
        or args.q8_projections != "all" or args.qsa_decode != "indexed-q8"
        or not args.integer_q8_projections or not args.joined_quantized_projections
        or not args.q8_shared_experts or not args.fused_gdn_decode or not args.tune_expert_rows
        or args.expert_activation != "all" or args.resident_expert_routing != "gpu"
    ):
        parser.error("projection profiling requires sparse graphs with joined integer Q8, tuned GPU-resident "
                     "experts and no Decode comparison or replay")
    if sum(comparisons) > 1:
        parser.error("compare one optimization at a time")
    if comparison and (args.replay_ids is not None or args.warmup_rounds < 1):
        parser.error("the Decode comparison requires free-running generation and at least one warmup")
    if (args.compare_gdn_q8_cache or args.compare_projection_kernels) and args.trace_decode is not None:
        parser.error("capture a single kernel configuration when tracing Decode")
    if comparison and args.short_qsa_graph and args.prompt_tokens + args.output_tokens <= 128:
        parser.error("the Decode comparison requires the dynamic path")
    if not 0 <= args.profile_qsa_steps < args.output_tokens or (args.profile_qsa_steps and not args.decode_segments):
        parser.error("QSA profiling requires segmented Decode and no more than output_tokens - 1 steps")
    if not 0 <= args.profile_eager_gdn_steps <= args.profile_qsa_steps:
        parser.error("eager GDN profiling must fit in the profiled Decode window")
    if args.profile_qsa_index_details and not (args.profile_qsa_steps and args.direct_qsa_index):
        parser.error("index stage profiling requires a profiling window and direct QSA indexing")
    original = PROMPTS[-1]
    repeats = (args.prompt_tokens + len(original) - 1) // len(original)
    prompt = list((original * repeats)[:args.prompt_tokens])
    if args.prompt_seed is not None:
        rng = torch.Generator().manual_seed(args.prompt_seed)
        prompt = torch.randint(100, 23000, (args.prompt_tokens,), generator=rng).tolist()
    replay = [int(token) for token in args.replay_ids.split(",")] if args.replay_ids is not None else None
    history = llama_history(args.compare_llama_history, prompt, args.output_tokens) if args.compare_llama_history else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.llama_server:
        if args.prefill_chunk_tokens is not None:
            parser.error("Prefill chunk size applies to the native runner")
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
    blas_policy = configure_qwen4_blas(device, args.blas_policy)
    trials = []
    profiles = []
    with open_qwen4_gguf(args.model) as checkpoint, ExitStack() as stack:
        with sample_memory(args.vram_file) as memory:
            start = perf_counter_ns()
            model = load_reference(
                checkpoint, args.config, device, args.expert_cache_mib, packed_decode=args.packed_expert_decode,
                q8_projections=args.q8_projections, fused_gdn=args.fused_gdn_decode, qsa_decode=args.qsa_decode,
                resident_routing=args.resident_expert_routing, q8_shared_experts=args.q8_shared_experts,
                graph_decode_blocks=args.graph_decode_blocks, decode_segments=args.decode_segments,
                expert_activation=args.expert_activation, fused_hyper_connection=args.fused_hyper_connection,
                integer_q8_projections=args.integer_q8_projections, short_qsa_graph=args.short_qsa_graph,
                fused_gdn_conv=args.fused_gdn_conv, direct_qsa_index=args.direct_qsa_index,
                joined_quantized_projections=args.joined_quantized_projections, host_ple=args.host_ple,
                bf16_hyper_gemv=args.bf16_hyper_gemv,
                packed_expert_prefill=args.packed_expert_prefill,
                indexed_qsa_prefill=args.indexed_qsa_prefill, blas_policy=blas_policy,
                fused_gdn_prefill=args.fused_gdn_prefill,
                fused_q8_prefill_dequant=args.fused_q8_prefill_dequant,
                gdn_prefill_scan=args.gdn_prefill_scan,
                reserve_qsa_kv=args.reserve_qsa_kv,
                qsa_shared_q8=args.qsa_shared_q8 or args.compare_qsa_shared_q8,
                gdn_q8_global_cache=args.gdn_q8_global_cache or args.compare_gdn_q8_cache,
                optimize_qsa_index=optimize_index,
                tune_expert_rows=args.tune_expert_rows or compare_rows,
                fuse_gdn_output_norm=args.fuse_gdn_output_norm or compare_norm,
                sparse_qsa_capacity=args.context_tokens if sparse else 0,
            )
            torch.cuda.synchronize()
            load_ns = perf_counter_ns() - start
            if args.profile_prefill:
                from profile_qwen4_breakdown import profile_prefill

                baseline = json.loads(args.profile_prefill.read_text())
                result = profile_prefill(model, prompt, baseline, args.rounds, capture_prefill,
                                         lazy_events=args.profile_lazy_events)
                result.update(prompt_seed=args.prompt_seed, blas_policy=blas_policy, model=args.model.name,
                              context_tokens=args.context_tokens, baseline=args.profile_prefill.name)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                return
            if args.profile_gdn_prefill:
                from profile_qwen4_gdn_prefill import profile_gdn_prefill

                result = profile_gdn_prefill(model, prompt)
                result.update(prompt_seed=args.prompt_seed, blas_policy=blas_policy, model=args.model.name)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                return
            if args.profile_projection_traffic:
                from profile_qwen4_traffic import profile_traffic

                result = profile_traffic(model, args.rounds)
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                return
            if sparse and (model.sparse_segments is None or not model.sparse_segments.supports_sparse(len(prompt), args.output_tokens)):
                parser.error("the first Decode step must already require QSA pruning")
            if args.reuse_prefill:
                with torch.inference_mode():
                    ids = torch.tensor([prompt], device=device)
                    logits, seed = prefill_prompt(model, ids, args.prefill_chunk_tokens)
                    torch.cuda.synchronize()

                def clone_prompt(*_: Any) -> tuple[torch.Tensor, Any]:
                    cache = deepcopy(seed)
                    torch.cuda.synchronize()
                    return logits, cache

                stack.enter_context(patch("mini_pd_engine.qwen4.prefill_prompt", clone_prompt))
            modes = (False, True) if comparison else (False,)
            gdn_projections = gdn_q8_cache_projections(model.model) if args.compare_gdn_q8_cache else []
            tuned_experts = [m for m in model.model.modules() if isinstance(m, DiskExperts)] if compare_rows else []
            tuned_gdn = [m for m in model.model.modules() if isinstance(m, SingleTokenGatedDeltaNet)] if compare_norm else []
            candidate_segments = None
            if ((args.compare_gdn_q8_cache or args.compare_projection_kernels)
                    and model.segments is not None and model.segments.replay):
                # Each arm captures and replays its own kernel configuration.
                candidate_segments = copy(model.segments)
                candidate_segments.graphs = {}
                candidate_segments.replays = 0
            layers = []
            if args.compare_qsa_shared_q8:
                from mini_pd_engine.qwen4_qsa import SingleTokenQSA

                layers = [m for m in model.model.modules() if isinstance(m, SingleTokenQSA) and m.joined_kv is not None]
                if not layers:
                    raise RuntimeError("no QSA layers support shared Q8 quantization")

            scalar_control = None
            scalar_projections = []
            if args.compare_scalar_kernels:
                from mini_pd_engine.qwen4_graph import SegmentedDecode
                from mini_pd_engine.qwen4_q8 import Q8Projection

                optimized_sparse = model.sparse_segments
                scalar_control = SegmentedDecode(
                    model.model, model.experts, optimized_sparse.spans, replay=True, fused_residuals=True,
                    sparse_capacity=optimized_sparse.sparse_capacity,
                )
                mode = args.compare_scalar_kernels
                scalar_control.optimize_state = mode == "traffic"
                optimized_sparse.optimize_state = mode != "wave"
                scalar_control.fuse_mlp_residuals = False
                optimized_sparse.fuse_mlp_residuals = mode in ("traffic", "all")
                for projection in model.model.modules():
                    if not isinstance(projection, Q8Projection) or not projection.wave_decode:
                        continue
                    if projection.codes.shape == (2048, 4096):
                        projection.wave_decode = optimized_sparse.fuse_mlp_residuals
                        if projection.wave_decode:
                            scalar_projections.append(projection)
                    elif mode in ("wave", "all"):
                        scalar_projections.append(projection)
                if mode != "state" and not scalar_projections:
                    raise RuntimeError("no eligible single-token Q8 projections")

            prefill_audits: list[dict[str, Any]] = []
            if args.compare_prefill:
                from mini_pd_engine.qwen4_q8 import Q8Projection
                from mini_pd_engine.qwen4_qsa import SingleTokenQSA

                qsa_modules = [m for m in model.model.modules() if isinstance(m, SingleTokenQSA) and m.indexed_prefill]
                if require_qsa and (
                    not qsa_modules or not all(m.optimize_prefill for m in qsa_modules)
                ):
                    raise RuntimeError("no indexed QSA Prefill modules")
                paired_modules = [m for m in model.model.modules() if isinstance(m, DiskExperts) and m.pair_experts]
                dequant_modules = [m for m in model.model.modules() if isinstance(m, Q8Projection) and m.fused_prefill_dequant]
                if "grouped" in candidates and not all(m.grouped_prefill for m in paired_modules):
                    raise RuntimeError("grouped Prefill requires pinned rocBLAS")
                from mini_pd_engine.qwen4_gdn_prefill import PairedPrefillScanGraph

                gdn_modules = [
                    m for m in model.model.modules() if isinstance(m, SingleTokenGatedDeltaNet) and m.fused_prefill
                ]
                candidate_scan = gdn_modules[0].prefill_scan_graph if gdn_modules else None
                control_scan = PairedPrefillScanGraph() if candidate_scan is not None else None
                if "gdn" in candidates and (candidate_scan is None or not candidate_scan.optimize):
                    raise RuntimeError("GDN comparison requires paired-updates-graph on gfx1151 with pinned rocBLAS")
                hc_norms = [m for m in model.model.modules() if isinstance(m, hyper.HyperPrefillNorm)]
                mixers = [m for m in model.model.modules() if isinstance(m, hyper.FusedHyperConnection)]
                hc_layers = [m for m in model.model.modules() if isinstance(m, hyper.HyperPrefillLayer)]
                if "hc" in candidates:
                    full, tail = divmod(len(prompt), args.prefill_chunk_tokens)
                    chunks = full + int(tail >= 4)
                    hc_calls = len(hc_norms) * chunks
                    inject_calls = 2 * len(hc_layers) * chunks
                    if args.compare_prefill == "hc-flow" and (not inject_calls or inject_calls + chunks != hc_calls):
                        raise RuntimeError("HC flow comparison requires all optimized layers and the final mixer")
                    if not hc_calls or args.prefill_chunk_tokens < 4:
                        raise RuntimeError("HC comparison requires optimized mixers and chunks of at least four tokens")
                if not paired_modules:
                    raise RuntimeError("paired Prefill requires gfx1151 with packed GPU experts")

            def request(enabled: bool) -> dict[str, object]:
                if args.compare_prefill:
                    active = prefill_stages(args.compare_prefill, enabled)
                    for norm in hc_norms:
                        norm.enabled = "hc" in active
                    for mixer in mixers:
                        mixer.prefill_mix = "hc-flow" in active
                    for layer in hc_layers:
                        layer.prefill_inject = "hc-flow" in active
                    for gdn_layer in gdn_modules:
                        gdn_layer.prefill_scan_graph = candidate_scan if "gdn" in active else control_scan
                    for expert in paired_modules:
                        expert.grouped_prefill = "grouped" in active
                    for module in qsa_modules:
                        module.optimize_prefill = "qsa" in active
                        module.prefill_split_channels = 64 if "split" in active else 32
                if args.compare_prefill == "experts":
                    for expert in paired_modules:
                        expert.pair_experts = enabled
                    for projection in dequant_modules:
                        projection.fused_prefill_dequant = enabled
                sparse_graphs = model.sparse_segments
                if args.compare_sparse_qsa_graph and not enabled:
                    sparse_graphs = None
                if args.compare_scalar_kernels:
                    for projection in scalar_projections:
                        projection.wave_decode = enabled
                    if not enabled:
                        sparse_graphs = scalar_control
                for layer in layers:
                    layer.shared_q8 = enabled
                reserved = enabled if args.compare_reserved_qsa_kv else args.reserve_qsa_kv
                for projection in gdn_projections:
                    projection.group_weight_cache = ".cg" if enabled else ""
                for expert in tuned_experts:
                    expert.tune_rows = enabled
                for gdn in tuned_gdn:
                    gdn.fused_output_norm = enabled
                segments = candidate_segments if enabled and candidate_segments is not None else model.segments
                optimized = enabled if args.compare_qsa_index else args.optimize_qsa_index
                return generate(
                    replace(model, reserve_qsa_kv=reserved, segments=segments, optimize_qsa_index=optimized,
                            sparse_segments=sparse_graphs),
                    prompt, args.output_tokens,
                    verify_tokens=(args.compare_verify_tokens or 0) if enabled else 0,
                    ignore_eos=True, phase_stats=True, replay_ids=history if enabled and history is not None else replay,
                    context_tokens=args.context_tokens,
                    prefill_chunk_tokens=args.prefill_chunk_tokens,
                )

            for warmup in range(args.warmup_rounds):
                for enabled in modes:
                    if not args.compare_prefill or warmup:
                        request(enabled)
                        continue
                    from profile_qwen4_decode_stages import profile_qsa_decode

                    ordered: dict[str, str | int] = {}
                    with ExitStack() as checks, capture_prefill() as audit, capture_logits(True) as logits, profile_qsa_decode(
                        len(prompt) + args.output_tokens, selections=ordered,
                    ):
                        if args.compare_prefill == "hc" and enabled:
                            checks.enter_context(audit_hc_norm(hc_calls))
                        if args.compare_prefill == "hc-flow" and enabled:
                            checks.enter_context(audit_hc_flow(hc_calls, inject_calls))
                        warm = request(enabled)
                    audit.update(output_ids=warm["output_ids"], phases=warm["phases"],
                                 decode_logits=logits, decode_qsa=ordered)
                    steps = args.output_tokens - 1
                    if (not audit["cache"] or logits["rows"] != steps or not ordered["calls"]
                            or ordered["calls"] != steps * len(model.sparse_segments.sparse)
                            or (args.indexed_qsa_prefill and not audit["prefill_qsa"]["calls"])):
                        raise RuntimeError("incomplete Prefill or Decode audit")
                    if enabled:
                        changed = [key for key in audit if audit[key] != prefill_audits[0][key]]
                        if changed:
                            raise RuntimeError(f"Prefill comparison changed {changed}")
                    prefill_audits.append(audit)
                    print(f"audited candidate={enabled} first={audit['first_logits']} cache={len(audit['cache'])}",
                          flush=True)
            for block in range(args.rounds):
                for enabled in modes if block % 2 == 0 else modes[::-1]:
                    trial = request(enabled)
                    timestamps = trial["token_ns"]
                    intervals = [last - first for first, last in zip(timestamps, timestamps[1:])]
                    trial["decode_tok_s"] = len(intervals) * 1e9 / sum(intervals)
                    trial["decode_median_ms"] = median(intervals) / 1e6
                    trial["decode_p95_ms"] = sorted(intervals)[(95 * len(intervals) - 1) // 100] / 1e6
                    trial["reserve_qsa_kv"] = enabled if args.compare_reserved_qsa_kv else args.reserve_qsa_kv
                    trial["qsa_shared_q8"] = enabled if args.compare_qsa_shared_q8 else args.qsa_shared_q8
                    trial["gdn_q8_global_cache"] = enabled if args.compare_gdn_q8_cache else args.gdn_q8_global_cache
                    trial["optimize_qsa_index"] = enabled if args.compare_qsa_index else args.optimize_qsa_index
                    trial["tune_expert_rows"] = enabled if compare_rows else args.tune_expert_rows
                    trial["fuse_gdn_output_norm"] = enabled if compare_norm else args.fuse_gdn_output_norm
                    trial["sparse_qsa_graph"] = enabled if args.compare_sparse_qsa_graph else args.sparse_qsa_graph
                    if args.compare_scalar_kernels:
                        trial["scalar_kernels"] = enabled
                    if args.compare_prefill:
                        trial["optimized_qsa_prefill"] = bool(qsa_modules and qsa_modules[0].optimize_prefill)
                        trial["qsa_split_channels"] = qsa_modules[0].prefill_split_channels if qsa_modules else None
                        trial["optimized_gdn_prefill"] = bool(
                            candidate_scan is not None and gdn_modules[0].prefill_scan_graph is candidate_scan
                        )
                        trial["fused_hc_prefill_flow"] = bool(hc_layers and hc_layers[0].prefill_inject and mixers[0].prefill_mix)
                        trial["fused_hc_prefill_norm"] = bool(hc_norms and hc_norms[0].enabled)
                        trial["grouped_prefill"] = paired_modules[0].grouped_prefill
                        trial["pair_experts"] = args.compare_prefill != "experts" or enabled
                        trial["fused_q8_prefill_dequant"] = trial["pair_experts"] and args.fused_q8_prefill_dequant
                        if any(trial[key] != prefill_audits[0][key] for key in ("output_ids", "phases")):
                            raise RuntimeError("timed Prefill request changed tokens or phase counts")
                        print(f"block {block + 1} candidate={enabled} TTFT={timestamps[0] / 1e9:.3f}s", flush=True)
                    if history is not None:
                        trial["llama_history"] = enabled
                    trial["block"] = block + 1
                    trials.append(trial)
                    if comparison:
                        print(f"block {block + 1} candidate={enabled}: {trial['decode_tok_s']:.2f} tok/s", flush=True)
        compare_selections = (args.compare_qsa_index or args.compare_sparse_qsa_graph
                              or args.compare_verify_tokens or args.compare_scalar_kernels)
        if args.profile_qsa_steps or compare_selections:
            from profile_qwen4_decode_stages import profile_qsa_decode

            # Keep the forced drafts completely separate from timed and free-running trials.
            for arm, enabled in enumerate((*modes, True) if args.compare_verify_tokens else modes):
                audit = arm == 2
                end = len(prompt) + args.output_tokens - 1
                eager_from = end - args.profile_eager_gdn_steps if args.profile_eager_gdn_steps else None
                selections: dict[str, str | int] | None = (
                    {} if compare_selections else None
                )
                with profile_qsa_decode(
                    end - args.profile_qsa_steps, eager_from=eager_from, index_details=args.profile_qsa_index_details,
                    selections=selections,
                ) as timings, capture_logits(bool(args.compare_verify_tokens or args.compare_scalar_kernels)) as logits_digest:
                    with ExitStack() as instrumentation:
                        if audit:
                            propose = audit_drafts(trials[0]["output_ids"])
                            instrumentation.enter_context(patch("mini_pd_engine.qwen4.draft_suffix", propose))
                        trial = request(enabled)
                profiles.append({
                    "audit_drafts": audit, "decode_logits": logits_digest,
                    "verification": trial.get("verification"),
                    "reserve_qsa_kv": enabled if args.compare_reserved_qsa_kv else args.reserve_qsa_kv,
                    "qsa_shared_q8": enabled if args.compare_qsa_shared_q8 else args.qsa_shared_q8,
                    "gdn_q8_global_cache": enabled if args.compare_gdn_q8_cache else args.gdn_q8_global_cache,
                    "optimize_qsa_index": enabled if args.compare_qsa_index else args.optimize_qsa_index,
                    "tune_expert_rows": enabled if compare_rows else args.tune_expert_rows,
                    "fuse_gdn_output_norm": enabled if compare_norm else args.fuse_gdn_output_norm,
                    "sparse_qsa_graph": enabled if args.compare_sparse_qsa_graph else args.sparse_qsa_graph,
                    "qsa_selection": selections,
                    "timings": timings, "output_ids": trial["output_ids"],
                })
        if args.trace_decode:
            trace_decode(model, prompt, args.trace_decode, args.output_tokens, args.prefill_chunk_tokens)
    report = {
        "device": torch.cuda.get_device_name(device),
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "blas_policy": blas_policy,
        "expert_cache_mib": args.expert_cache_mib,
        "packed_expert_decode": args.packed_expert_decode or args.resident_expert_routing is not None,
        "packed_expert_prefill": args.packed_expert_prefill,
        "indexed_qsa_prefill": args.indexed_qsa_prefill,
        "q8_projections": args.q8_projections,
        "fused_gdn_decode": args.fused_gdn_decode,
        "fused_gdn_prefill": args.fused_gdn_prefill,
        "gdn_prefill_scan": args.gdn_prefill_scan,
        "fused_q8_prefill_dequant": args.fused_q8_prefill_dequant,
        "qsa_decode": args.qsa_decode,
        "reserve_qsa_kv": args.reserve_qsa_kv,
        "compare_reserved_qsa_kv": args.compare_reserved_qsa_kv,
        "qsa_shared_q8": args.qsa_shared_q8,
        "compare_qsa_shared_q8": args.compare_qsa_shared_q8,
        "gdn_q8_global_cache": args.gdn_q8_global_cache,
        "compare_gdn_q8_cache": args.compare_gdn_q8_cache,
        "gdn_q8_cache_graph_replays": candidate_segments.replays if args.compare_gdn_q8_cache and candidate_segments else 0,
        "tune_expert_rows": args.tune_expert_rows,
        "fuse_gdn_output_norm": args.fuse_gdn_output_norm,
        "compare_projection_kernels": args.compare_projection_kernels,
        "projection_candidate_graph_replays": candidate_segments.replays if args.compare_projection_kernels and candidate_segments else 0,
        "profile_qsa_steps": args.profile_qsa_steps,
        "profile_qsa_index_details": args.profile_qsa_index_details,
        "profile_eager_gdn_steps": args.profile_eager_gdn_steps,
        "optimize_qsa_index": args.optimize_qsa_index,
        "compare_qsa_index": args.compare_qsa_index,
        "qsa_profiles": profiles,
        "warmup_rounds": args.warmup_rounds,
        "context_tokens": args.context_tokens,
        "prompt_seed": args.prompt_seed,
        "prefill_chunk_tokens": args.prefill_chunk_tokens,
        "resident_expert_routing": args.resident_expert_routing,
        "q8_shared_experts": args.q8_shared_experts,
        "graph_decode_blocks": args.graph_decode_blocks,
        "expert_storage_bytes": model.experts.bytes,
        "decode_segments": args.decode_segments,
        "expert_activation": args.expert_activation,
        "fused_hyper_connection": args.fused_hyper_connection,
        "integer_q8_projections": args.integer_q8_projections,
        "sparse_qsa_graph": args.sparse_qsa_graph,
        "compare_sparse_qsa_graph": args.compare_sparse_qsa_graph,
        "reuse_prefill": args.reuse_prefill,
        "compare_verify_tokens": args.compare_verify_tokens,
        "compare_scalar_kernels": args.compare_scalar_kernels,
        "scalar_control_layers": scalar_control.sparse_replays if scalar_control is not None else 0,
        "sparse_qsa_layer_replays": model.sparse_segments.sparse_replays if model.sparse_segments else 0,
        "sparse_segment_replays": model.sparse_segments.replays if model.sparse_segments else 0,
        "short_qsa_graph": args.short_qsa_graph,
        "short_qsa_graph_replays": model.short_segments.replays if model.short_segments else 0,
        "fused_gdn_conv": args.fused_gdn_conv,
        "direct_qsa_index": args.direct_qsa_index,
        "joined_quantized_projections": args.joined_quantized_projections,
        "host_ple": args.host_ple,
        "bf16_hyper_gemv": args.bf16_hyper_gemv,
        "segment_graph_replays": model.segments.replays if model.segments else 0,
        "load_ns": load_ns,
        "trials": trials,
        "memory": memory,
    }
    if args.compare_prefill:
        report["compare_prefill"] = args.compare_prefill
        report["prefill_audits"] = prefill_audits
        if args.compare_prefill == "hc":
            report["hc_norm_audit"] = {"calls": hc_calls, "bf16_differences": 0}
        if args.compare_prefill == "hc-flow":
            report["hc_flow_audit"] = {"mix_calls": hc_calls, "inject_calls": inject_calls, "bf16_differences": 0}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if history is not None:
        # The histories can diverge. Each arm must still reproduce its own predictions.
        for enabled in modes:
            arm = [trial for trial in trials if trial["llama_history"] == enabled]
            if (len(arm) != args.rounds or len(arm[0]["output_ids"]) != args.output_tokens
                    or any(t.get("replay_ids") != (history if enabled else None)
                           or t["output_ids"] != arm[0]["output_ids"] for t in arm)):
                raise SystemExit("inconsistent Decode history or predictions within a history arm")
    elif comparison:
        expected = trials[0]["output_ids"]
        if len(expected) != args.output_tokens or any(trial["output_ids"] != expected for trial in trials):
            raise SystemExit("Decode comparison changed the free-running output sequence")
    if profiles and any(profile["output_ids"] != trials[0]["output_ids"] for profile in profiles):
        raise SystemExit("Decode profiling changed the output sequence")
    if compare_selections:
        baseline, candidate = (profile["qsa_selection"] for profile in profiles[:2])
        if args.compare_verify_tokens:
            expected_steps = args.output_tokens - 1
            logits_digest = profiles[0]["decode_logits"]
            if (baseline["calls"] != expected_steps * len(model.sparse_segments.sparse)
                    or profiles[2]["qsa_selection"] != baseline or logits_digest["rows"] != expected_steps
                    or any(p["decode_logits"] != logits_digest for p in profiles[1:])):
                raise SystemExit("verification changed target logits or ordered QSA selections")
            audit_stats = profiles[2]["verification"]
            if args.output_tokens >= 124 and (audit_stats["attempted"] - audit_stats["accepted"] != 12
                                              or not audit_stats["accepted"]):
                raise SystemExit("verification did not exercise every rollback and acceptance case")
        if args.compare_scalar_kernels:
            digest = profiles[0]["decode_logits"]
            if (digest["rows"] != args.output_tokens - 1 or profiles[1]["decode_logits"] != digest
                    or not scalar_control.sparse_replays or not model.sparse_segments.sparse_replays):
                raise SystemExit("scalar comparison requires two graph arms and identical full Decode logits")
        if args.compare_sparse_qsa_graph or args.compare_scalar_kernels:
            expected_calls = len(model.sparse_segments.sparse) * (args.output_tokens - 1)
            if baseline["calls"] != expected_calls or any(t["phases"] != trials[0]["phases"] for t in trials):
                raise SystemExit("sparse graph comparison changed the number of selections or phase counters")
        if not baseline["calls"] or baseline != candidate:
            raise SystemExit("QSA index comparison requires identical nonempty ordered KV selections")
    if args.profile_eager_gdn_steps and args.compare_projection_kernels:
        stages = profiles[1]["timings"]
        if compare_rows:
            expected = ["moe_gate_up_matvec_full_rows"]
            if args.expert_activation == "all":
                expected.append("moe_down_matvec_full_rows")
            if any(stage not in stages for stage in expected):
                raise SystemExit("Decode profiling did not exercise the tuned expert row tiles")
        if compare_norm and "gdn_output_norm_fused" not in stages:
            raise SystemExit("Decode profiling did not exercise the fused output normalization")


if __name__ == "__main__":
    main()
