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
            q8_shared_experts=args.q8_shared_experts,
        )
        prompt = ([100, 1200, 456, 25] * ((args.context + 3) // 4))[:args.context]
        flags = {"qsa_unpadded": True} if args.qsa_decode else {}
        initial = model.model(input_ids=torch.tensor([prompt], device="cuda"), use_cache=True, logits_to_keep=1)
        token = initial.logits[:, -1].argmax(-1, keepdim=True)
        cache = initial.past_key_values

        def step(ids: torch.Tensor, position: int) -> torch.Tensor:
            if model.segments is not None:
                return model.segments.step(ids, cache, position, qsa_unpadded=bool(flags))
            return model.model(input_ids=ids, cache=cache, use_cache=True, logits_to_keep=1, **flags).logits

        if model.segments is not None:
            model.segments.begin_request(cache)
        token = step(token, args.context)[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()

        with ExitStack() as hooks:
            modules = {
                "self_attn", "indexer", "q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj",
                "experts", "shared_expert", "attn_hyper_connection", "mlp_hyper_connection",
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
