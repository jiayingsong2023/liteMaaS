"""M9 single-request control and per-request bit audits, independent of the new runtime."""

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
import transformers

from mini_pd_engine import qwen4, qwen4_qsa
from mini_pd_engine.gguf import open_qwen4_gguf
from mini_pd_engine.qwen4_graph import SegmentedDecode
from mini_pd_engine.qwen4_sparse_graph import SparseQSAGraph
from profile_qwen4_breakdown import snapshot


CHUNK = 2048
LENGTHS = {4096: 3583, 32768: 32253}
ARCHIVES = {4096: "ab-4096.json", 32768: "varied-32768.json"}
SETTINGS: dict[str, Any] = dict(
    packed_decode=True, packed_expert_prefill=True, indexed_qsa_prefill=True,
    q8_projections="all", fused_gdn=True, fused_gdn_prefill=True, fused_q8_prefill_dequant=True,
    gdn_prefill_scan="paired-updates-graph", qsa_decode="indexed-q8", resident_routing="gpu",
    q8_shared_experts=True, decode_segments="graph", expert_activation="all",
    fused_hyper_connection=True, integer_q8_projections=True, fused_gdn_conv=True,
    direct_qsa_index=True, joined_quantized_projections=True, host_ple=True,
    bf16_hyper_gemv=True, tune_expert_rows=True, fuse_gdn_output_norm=True,
)


def make_prompt(length: int, seed: int = 113) -> list[int]:
    if length < 1:
        raise ValueError("prompt must be non-empty")
    return torch.randint(100, 23000, (length,), generator=torch.Generator().manual_seed(seed)).tolist()


@contextmanager
def load_model(args: argparse.Namespace, *, expert_pipe: Connection | None = None,
               prefetch_ple: bool = False) -> Iterator[qwen4.ReferenceModel]:
    """Use the same pinned rocBLAS and HC-flow settings as the archived comparison."""
    device = torch.device("cuda", 0)
    policy = qwen4.configure_qwen4_blas(device, "rocblas")
    with open_qwen4_gguf(args.model) as checkpoint:
        options = SETTINGS.copy()
        if expert_pipe is not None:
            from mini_pd_engine.qwen4_weight_ipc import MAX_EXPERT_OFFER, import_experts
            shared = import_experts(expert_pipe.recv_bytes(MAX_EXPERT_OFFER), checkpoint, device)
            options["shared_experts"] = shared
        model = qwen4.load_reference(
            checkpoint, args.config, device, 4096, sparse_qsa_capacity=args.context_tokens,
            blas_policy=policy, prefetch_ple=prefetch_ple, **options,
        )
        if expert_pipe is not None and model.experts.slab.data_ptr() != shared.data_ptr():
            raise RuntimeError("imported expert slab was not bound")
        torch.cuda.synchronize()
        yield model


def _raw(tensor: torch.Tensor) -> bytes:
    return tensor.reshape(-1).view(torch.uint8).cpu().numpy().tobytes()


class Audit:
    """Scope capture to one active request at a time on the single execution thread."""

    def __init__(self) -> None:
        self._prefill: dict[str, Any] = {}
        self._indices = sha256()
        self._calls = 0
        self._logits = sha256()
        self._rows = 0
        self._decode = sha256()
        self._selections = 0

    def prefill(self, logits: torch.Tensor, cache: Any) -> None:
        if self._prefill:
            raise RuntimeError("multiple final Prefill events for one request")
        self._prefill = snapshot(logits, cache)

    def selection(self, indices: torch.Tensor) -> None:
        self._decode.update(_raw(indices))
        self._selections += 1

    def logits(self, logits: torch.Tensor) -> None:
        self._logits.update(_raw(logits))
        self._rows += logits.shape[1]

    @contextmanager
    def capture(self) -> Iterator[None]:
        attention = qwen4_qsa.indexed_prefill_attention
        select = SparseQSAGraph.select
        step = SegmentedDecode.step

        def indexed(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, indices: torch.Tensor,
                    *args: Any, **kwargs: Any) -> torch.Tensor:
            self._indices.update(_raw(indices))
            self._calls += 1
            return attention(q, k, v, indices, *args, **kwargs)

        def rank(*args: Any, **kwargs: Any) -> torch.Tensor:
            indices = select(*args, **kwargs)
            self.selection(indices)
            return indices

        def row(*args: Any, **kwargs: Any) -> torch.Tensor:
            logits = step(*args, **kwargs)
            self.logits(logits)
            return logits

        with (
            patch.object(qwen4_qsa, "indexed_prefill_attention", indexed),
            patch.object(SparseQSAGraph, "select", rank),
            patch.object(SegmentedDecode, "step", row),
        ):
            yield

    def prefill_report(self) -> dict[str, Any]:
        return {
            "first_logits": self._prefill["first_logits"],
            "cache": {key: list(entry) for key, entry in self._prefill["cache"].items()},
            "prefill_qsa": {"calls": self._calls, "sha256": self._indices.hexdigest()},
        }

    def decode_report(self) -> dict[str, Any]:
        return {
            "decode_logits": {"rows": self._rows, "sha256": self._logits.hexdigest()},
            "decode_qsa": {"calls": self._selections, "sha256": self._decode.hexdigest()},
        }

    def report(self, output_ids: list[int]) -> dict[str, Any]:
        return {**self.prefill_report(), **self.decode_report(), "output_ids": list(output_ids)}


def check(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    keys = ("first_logits", "cache", "prefill_qsa", "decode_logits", "decode_qsa", "output_ids")
    changed = [key for key in keys if not actual.get(key) or actual[key] != expected.get(key)]
    if changed:
        raise RuntimeError(f"M9 bit audit changed {changed}")


def run(args: argparse.Namespace) -> dict[str, Any]:
    archive = Path(__file__).parent / "results/2026-12-14/qwen4-hc-flow" / ARCHIVES[args.context_tokens]
    prior = json.loads(archive.read_text())
    prompt = make_prompt(LENGTHS[args.context_tokens])
    prompt_hash = sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    if prompt_hash != prior["prompt_sha256_json"] or args.output_tokens != prior["output_tokens"]:
        raise ValueError("prompt or output length differs from archived HC candidate")
    audit = Audit()
    original = qwen4.prefill_prompt

    def record(*values: Any, **kwargs: Any) -> tuple[torch.Tensor, Any]:
        logits, cache = original(*values, **kwargs)
        audit.prefill(logits, cache)
        return logits, cache

    def request() -> dict[str, Any]:
        return qwen4.generate(
            model, prompt, args.output_tokens, context_tokens=args.context_tokens,
            ignore_eos=True, phase_stats=True, prefill_chunk_tokens=CHUNK,
        )

    with load_model(args) as model:
        with audit.capture(), patch.object(qwen4, "prefill_prompt", record):
            warm = request()
        result = audit.report(warm["output_ids"])
        expected = prior["prefill_audits"][1]
        check(result, expected)
        if warm["phases"] != expected["phases"]:
            raise RuntimeError("reference phase counters changed")
        print("Full audit matches", archive.name, flush=True)
        measured = request()
        if any(warm[k] != measured[k] for k in ("output_ids", "finish_reason", "phases")):
            raise RuntimeError("timed trial differs from audited generation")
    times = measured["token_ns"]
    return {
        "torch": torch.__version__, "hip": torch.version.hip, "device": torch.cuda.get_device_name(0),
        "transformers": transformers.__version__, "blas_policy": "rocblas", "settings": SETTINGS,
        "model": args.model.name, "config_sha256": sha256(args.config.read_bytes()).hexdigest(),
        "context_tokens": args.context_tokens, "prompt_tokens": len(prompt), "prompt_seed": 113,
        "prompt_sha256_json": prompt_hash, "prefill_chunk_tokens": CHUNK, "output_tokens": args.output_tokens,
        "matched_archive": archive.name, "audit": result, "phases": measured["phases"],
        "ttft_ms": times[0] / 1e6, "elapsed_ms": times[-1] / 1e6,
        "decode_tok_s": (len(times) - 1) * 1e9 / (times[-1] - times[0]), "token_ns": times,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--context-tokens", type=int, choices=LENGTHS, required=True)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.output, result["ttft_ms"], result["decode_tok_s"])


if __name__ == "__main__":
    main()
