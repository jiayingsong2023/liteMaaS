"""Qwen4 paged vs original M9 engines, using the archived full bit audit."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

import torch

from m9_baseline import Audit, CHUNK, LENGTHS, check, load_model, make_prompt
from mini_pd_engine.qwen4 import ReferenceModel
from mini_pd_engine.qwen4_qsa import _indexed_split, _prefill_indexed_split
from mini_pd_engine.qwen4_runtime import Qwen4Runtime
from run_m9 import drained, expected, interleave, local


def check_pages(row: dict[str, Any]) -> None:
    for key in ("stats", "cancel_after_t2"):
        if key not in row:
            continue
        stats = row[key]
        if stats.get("total_pages") is None:
            raise RuntimeError("not a paged run")
        if (stats["free_pages"] != stats["total_pages"] or stats["state_slots"]
                or stats["reserved_pages"] or stats["assigned_pages"] or not stats["peak_pages"]):
            raise RuntimeError(f"invalid page lifecycle {stats}")


def boundaries(model: ReferenceModel) -> list[dict[str, Any]]:
    """Rotate the same slot between short, sparse and near-limit prompts."""
    engines = [Qwen4Runtime(model, context_tokens=4096, max_active=1, paged=p) for p in (False, True)]
    rows = []
    for length in (1, 15, 16, 17, 2049, 2051, 4088, 15):
        prompt = make_prompt(length, 115 + len(rows))
        audits = []
        for engine in engines:
            audit = Audit()
            ids = []
            engine.submit("edge", prompt, 8, tenant="bench", ignore_eos=True, on_prefill=audit.prefill)
            with audit.capture():
                while engine.next_request:
                    event = engine.advance()
                    if event is not None:
                        ids.append(event.token_id)
            stats = drained(engine)
            if len(ids) != 8 or any(i is None for i in ids):
                raise RuntimeError(f"incomplete boundary output for {length}")
            audits.append(audit.report(ids))
        check(audits[1], audits[0])
        check_pages({"stats": stats})
        summary = dict(prompt_tokens=length, output_ids=ids, tensors=len(audits[1]["cache"]),
                       decode_logits=audits[1]["decode_logits"], free_pages=stats["free_pages"])
        rows.append(summary)
        print("boundary", summary, flush=True)
    return rows


def measure(args: argparse.Namespace, model: ReferenceModel) -> list[dict[str, Any]]:
    size = args.context_tokens
    reference = {"A": expected(args, size)}
    prompt = {"A": make_prompt(LENGTHS[size])}
    rows: list[dict[str, Any]] = []
    engines: dict[bool, Qwen4Runtime] = {}
    residents: dict[bool, int] = {}
    for trial in range(args.pairs + 1):
        for paged in ((False, True) if trial % 2 else (True, False)):
            gc.collect()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            if not trial:
                engines[paged] = Qwen4Runtime(model, context_tokens=size, max_active=1, paged=paged)
            torch.cuda.reset_peak_memory_stats()
            result = local(engines[paged], reference, prompt, not trial)
            torch.cuda.synchronize()
            if paged:
                check_pages(result)
            if not trial:
                residents[paged] = torch.cuda.memory_allocated() - before
            result.update(trial=trial, paged=paged, allocated_before=before,
                          retained_increment=residents[paged], peak_allocated=torch.cuda.max_memory_allocated(),
                          peak_increment=torch.cuda.max_memory_allocated() - before)
            rows.append(result)
            print(trial, paged, result.get("A", "full audit passed"), result["peak_increment"], flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--baselines", type=Path, default=Path(__file__).parent / "results/2026-12-14/m9")
    parser.add_argument("--context-tokens", type=int, choices=LENGTHS, default=32768)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--boundaries", action="store_true", help="also audit short and near-limit 4K prompts")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.boundaries and args.context_tokens != 4096:
        parser.error("--boundaries requires --context-tokens 4096")
    if args.pairs < 1 or (args.mixed and args.context_tokens != 32768):
        parser.error("need at least one timed pair and 32K capacity for mixed workloads")
    report: dict[str, Any] = dict(model=args.model.name, config_sha256=sha256(args.config.read_bytes()).hexdigest(),
                                  context=args.context_tokens, mixed=args.mixed, chunk=CHUNK, page_size=16,
                                  torch=torch.__version__, hip=torch.version.hip)
    with load_model(args) as model:
        report["device"] = torch.cuda.get_device_name()
        if args.mixed:
            rows = interleave(args, model, paged=True)
            for row in rows:
                check_pages(row)
        else:
            rows = measure(args, model)
            if args.boundaries:
                report["boundaries"] = boundaries(model)
        report["kernel_resource_columns"] = ["vgprs", "spills", "shared_bytes", "warps"]
        report["kernels"] = {
            fn.__name__: sorted({
                (k.n_regs, k.n_spills, k.metadata.shared, k.metadata.num_warps)
                for k in fn.device_caches[torch.cuda.current_device()][0].values()
            })
            for fn in (_indexed_split, _prefill_indexed_split)
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**report, "rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
