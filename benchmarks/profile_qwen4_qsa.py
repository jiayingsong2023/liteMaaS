"""Collect ROCTx phase markers for one warmed Qwen4 QSA Decode step."""

import argparse
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from ctypes import CDLL, c_char_p
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch

from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4 import load_reference
from mini_pd_engine import qwen4_qsa


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--qsa-decode", choices=("indexed", "indexed-q8"))
    parser.add_argument("--resident-expert-routing", choices=("cpu", "gpu"))
    parser.add_argument("--decode-segments", choices=("eager", "graph"))
    parser.add_argument("--graph-decode-blocks", action="store_true")
    parser.add_argument("--q8-shared-experts", action="store_true")
    parser.add_argument("--expert-activation", choices=("bf16", "gate-up", "all"), default="bf16")
    parser.add_argument("--fused-hyper-connection", action="store_true")
    parser.add_argument("--integer-q8-projections", action="store_true")
    parser.add_argument("--fused-gdn-conv", action="store_true")
    parser.add_argument("--direct-qsa-index", action="store_true")
    parser.add_argument("--joined-quantized-projections", action="store_true")
    parser.add_argument("--host-ple", action="store_true")
    parser.add_argument("--short-qsa-graph", action="store_true")
    parser.add_argument("--bf16-hyper-gemv", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.context <= 4094:
        parser.error("leave room for two Decode steps in the 4096-token context")
    from transformers.models.qwen4_moe import modeling_qwen4_moe as hf

    rt = CDLL("librocprofiler-sdk-roctx.so.1")
    rt.roctxRangePushA.argtypes = [c_char_p]
    rt.roctxProfilerPause(0)

    @contextmanager
    def mark(label: str) -> Iterator[None]:
        rt.roctxRangePushA(label.encode())
        try:
            yield
        finally:
            rt.roctxRangePop()

    def wrap(func: Callable[..., Any], label: str) -> Callable[..., Any]:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with mark(label):
                return func(*args, **kwargs)
        return wrapped

    with open_qwen4_gguf(args.model) as checkpoint:
        model = load_reference(
            checkpoint, args.config, torch.device("cuda", 0), 4096,
            packed_decode=True, q8_projections="all", fused_gdn=True, qsa_decode=args.qsa_decode,
            resident_routing=args.resident_expert_routing,
            decode_segments=args.decode_segments, graph_decode_blocks=args.graph_decode_blocks,
            q8_shared_experts=args.q8_shared_experts, expert_activation=args.expert_activation,
            fused_hyper_connection=args.fused_hyper_connection, integer_q8_projections=args.integer_q8_projections,
            fused_gdn_conv=args.fused_gdn_conv, direct_qsa_index=args.direct_qsa_index,
            joined_quantized_projections=args.joined_quantized_projections, host_ple=args.host_ple,
            short_qsa_graph=args.short_qsa_graph, bf16_hyper_gemv=args.bf16_hyper_gemv,
        )
        prompt = ([100, 1200, 456, 25] * ((args.context + 3) // 4))[:args.context]
        flags = {"qsa_unpadded": True} if args.qsa_decode else {}
        initial = model.model(input_ids=torch.tensor([prompt], device="cuda"), use_cache=True, logits_to_keep=1)
        token = initial.logits[:, -1].argmax(-1, keepdim=True)
        cache = initial.past_key_values
        segments = model.short_segments if args.short_qsa_graph and args.context <= 126 else model.segments
        history = prompt.copy() if args.host_ple else None

        def step(ids: torch.Tensor, position: int) -> torch.Tensor:
            if segments is not None:
                return segments.step(ids, cache, position, qsa_unpadded=bool(flags), ple_history=history)
            return model.model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1, **flags).logits

        if segments is not None:
            segments.begin_request(cache)
        if history is not None:
            history.append(int(token.item()))
        token = step(token, args.context)[:, -1].argmax(-1, keepdim=True)
        if history is not None:
            history.append(int(token.item()))
        torch.cuda.synchronize()

        with ExitStack() as hooks:
            modules = {
                "self_attn", "indexer", "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj",
                "experts", "shared_expert", "attn_hyper_connection", "mlp_hyper_connection", "ple", "lm_head",
                "linear_attn", "in_proj_a", "in_proj_b", "norm", "gate",
            }
            for name, module in model.model.named_modules():
                label = name.rsplit(".", 1)[-1]
                if label in modules:
                    hooks.enter_context(patch.object(module, "forward", wrap(module.forward, label)))
            for name, label in (
                ("build_attention_mask_from_topk", "dense_mask"), ("select_compression_indices", "topk_select"),
                ("prepare_compression_groups", "groups"),
            ):
                hooks.enter_context(patch.object(hf, name, wrap(getattr(hf, name), label)))
            for target, name, label in (
                (cache, "update", "kv_append"), (cache, "update_compressed_states", "compressed_append"),
                (qwen4_qsa, "indexed_attention", "kv_read_attention"),
                (qwen4_qsa, "maintain_index_history", "index_history"),
            ):
                hooks.enter_context(patch.object(target, name, wrap(getattr(target, name), label)))
            get_interface = hf.ALL_ATTENTION_FUNCTIONS.get_interface

            def attention_interface(*args: Any, **kwargs: Any) -> Callable[..., Any]:
                return wrap(get_interface(*args, **kwargs), "kv_read_attention")

            hooks.enter_context(patch.object(hf.ALL_ATTENTION_FUNCTIONS, "get_interface", attention_interface))
            rt.roctxProfilerResume(0)
            try:
                with mark("decode"):
                    step(token, args.context + 1)
                    torch.cuda.synchronize()
            finally:
                rt.roctxProfilerPause(0)


if __name__ == "__main__":
    main()
