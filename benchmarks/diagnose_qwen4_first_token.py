"""Record the Qwen4 4K Prefill logits before the native Decode benchmark."""

import argparse
from collections import Counter
from contextlib import ExitStack
from functools import wraps
import hashlib
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from unittest.mock import patch

import torch

from mini_pd_engine import qwen4
import run_qwen4_decode


class MarkedOperatorComplete(Exception):
    """End the probe after the marked GEMM, before any graph replay."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits-output", required=True, type=Path)
    parser.add_argument("--layers", type=str, help="Comma-separated module paths in the Qwen4 model")
    parser.add_argument("--scope", help="Restrict operator fingerprints to one model module")
    parser.add_argument("--operators", help="Comma-separated module:attribute operator names")
    parser.add_argument("--operator-inputs", action="store_true")
    parser.add_argument("--operator-limit", type=int, help="Maximum samples per operator in each Prefill")
    parser.add_argument("--dump-first", nargs=2, metavar=("OPERATOR", "PATH"), help="Save the first matched call")
    parser.add_argument("--blas", choices=("cublas", "cublaslt"), help="Pin the PyTorch GPU BLAS preference")
    parser.add_argument("--mark-first", help="Collect this operator with rocprofv3 and exit before graph replay")
    args, remaining = parser.parse_known_args()
    if remaining and remaining[0] == "--":
        remaining = remaining[1:]
    paths = args.layers.split(",") if args.layers else []
    operators = args.operators.split(",") if args.operators else []
    if args.operator_limit is not None and args.operator_limit < 1:
        parser.error("--operator-limit must be positive")
    if args.mark_first and args.mark_first not in operators:
        parser.error("--mark-first must name an operator from --operators")
    if args.dump_first and args.dump_first[0] not in operators:
        parser.error("--dump-first must name an operator from --operators")
    records: list[dict[str, object]] = []
    dumped = False
    traced = False
    prefill = qwen4.prefill_prompt
    if args.blas:
        torch.backends.cuda.preferred_blas_library(args.blas)
        # The diagnostic's explicit backend selection owns this invocation.
        remaining.extend(("--blas-policy", "inherit"))
    args.logits_output.parent.mkdir(parents=True, exist_ok=True)

    def save(entry: dict[str, object]) -> None:
        records.append(entry)
        args.logits_output.write_text(json.dumps(records, indent=2) + "\n")

    roctx = None
    if args.mark_first:
        from ctypes import CDLL, c_char_p

        roctx = CDLL("librocprofiler-sdk-roctx.so.1")
        roctx.roctxRangePushA.argtypes = [c_char_p]
        roctx.roctxProfilerPause(0)

    def observed(model: qwen4.ReferenceModel, ids: torch.Tensor, chunk: int | None) -> tuple[torch.Tensor, Any]:
        captured: list[dict[str, object]] = []
        calls: Counter[str] = Counter()
        active = args.scope is None

        def observe(value: Any, name: str) -> None:
            tensor = value[0] if isinstance(value, tuple) else value
            flat = tensor.detach().contiguous().cpu()
            captured.append({
                "module": name, "shape": list(flat.shape),
                "strides": list(tensor.stride()), "alignment": tensor.data_ptr() & -tensor.data_ptr(),
                "sha256": hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest(),
            })

        def enter(*_: Any) -> None:
            nonlocal active
            active = True

        def leave(*_: Any) -> None:
            nonlocal active
            active = False

        def wrap(fn: Any, name: str) -> Any:
            @wraps(fn)
            def run(*fn_args: Any, **kwargs: Any) -> Any:
                nonlocal dumped, traced
                marked = active and roctx is not None and not traced and name == args.mark_first
                if marked:
                    traced = True
                    torch.cuda.synchronize()
                    roctx.roctxProfilerResume(0)
                    roctx.roctxRangePushA(b"qwen4_first_gdn_gram")
                    try:
                        value = fn(*fn_args, **kwargs)
                        torch.cuda.synchronize()
                    finally:
                        roctx.roctxRangePop()
                        roctx.roctxProfilerPause(0)
                else:
                    value = fn(*fn_args, **kwargs)
                if (active and not torch.cuda.is_current_stream_capturing()
                        and (args.operator_limit is None or calls[name] < args.operator_limit)):
                    calls[name] += 1
                    if args.operator_inputs:
                        for index, tensor in enumerate(fn_args):
                            if isinstance(tensor, torch.Tensor):
                                observe(tensor, f"{name}.input{index}")
                    observe(value, name)
                    if args.dump_first and not dumped and name == args.dump_first[0]:
                        torch.save({
                            "inputs": [x.cpu() for x in fn_args if isinstance(x, torch.Tensor)],
                            "output": value.cpu(),
                        }, args.dump_first[1])
                        dumped = True
                if marked:
                    save({"operator": name, "blas_preference": str(torch.backends.cuda.preferred_blas_library()),
                          "layers": captured})
                    raise MarkedOperatorComplete
                return value
            return run

        with ExitStack() as hooks:
            if args.scope:
                module = model.model.get_submodule(args.scope)
                hooks.callback(module.register_forward_pre_hook(enter).remove)
                hooks.callback(module.register_forward_hook(leave, always_call=True).remove)
            for name in paths:
                def hook(module: Any, inputs: tuple[object, ...], value: Any, label: str = name) -> None:
                    observe(value, label)
                hooks.callback(model.model.get_submodule(name).register_forward_hook(hook).remove)
            for name in operators:
                owner, attr = name.split(":", 1)
                module = import_module(owner)
                owners = attr.split(".")
                for component in owners[:-1]:
                    module = getattr(module, component)
                attr = owners[-1]
                hooks.enter_context(patch.object(module, attr, wrap(getattr(module, attr), name)))
            start = perf_counter_ns()
            logits, cache = prefill(model, ids, chunk)
        last = logits[:, -1].detach().contiguous().cpu().flatten()
        values, order = last.topk(8)
        entry = {
            "request": len(records) + 1, "prompt_tokens": ids.shape[-1], "ttft_probe_ns": perf_counter_ns() - start,
            "argmax": int(last.argmax()), "dtype": str(last.dtype),
            "blas_preference": str(torch.backends.cuda.preferred_blas_library()),
            "sha256": hashlib.sha256(last.view(torch.uint8).numpy().tobytes()).hexdigest(),
            "top": list(zip(order.tolist(), values.tolist(), strict=True)),
            "candidate_logits": {i: float(last[i]) for i in (100, 17317)},
            "layers": captured,
        }
        save(entry)
        print(f"request {entry['request']} logits {entry['candidate_logits']} argmax {entry['argmax']}", flush=True)
        return logits, cache

    with patch.object(qwen4, "prefill_prompt", observed), patch("sys.argv", [run_qwen4_decode.__file__, *remaining]):
        try:
            run_qwen4_decode.main()
        except MarkedOperatorComplete:
            pass


if __name__ == "__main__":
    main()
