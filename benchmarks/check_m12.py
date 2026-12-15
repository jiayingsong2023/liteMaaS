"""Inject interruptions into a live paged Prefill and audit the surviving Decode."""

import argparse
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

from m9_baseline import Audit, CHUNK, check, load_model, make_prompt
from run_m9 import drained, expected
from mini_pd_engine import CapacityError
from mini_pd_engine.qwen4_runtime import Qwen4Runtime


class InjectedError(RuntimeError):
    """An application error after an additional group of layers wrote to the slot."""


def interruptions(runtime: Qwen4Runtime, control: dict[str, Any]) -> dict[str, Any]:
    live, fresh = Audit(), Audit()
    prompt = make_prompt(3583)
    survivor = runtime.submit("live", prompt, 512, tenant="a", ignore_eos=True, on_prefill=live.prefill)
    outputs: list[int] = []

    def decode() -> None:
        with live.capture():
            for event in runtime.advance_batch():
                if (event.attempt_id != survivor or event.token_index != len(outputs) or event.token_id is None
                        or event.finish_reason != ("length" if len(outputs) == 511 else None)):
                    raise RuntimeError("surviving stream changed")
                outputs.append(event.token_id)

    while len(outputs) < 8:
        decode()
    attempts = []
    old = ""
    for i, (mode, offset, layer) in enumerate((("cancel", 0, 4), ("timeout", 0, 36), ("fault", CHUNK, 12))):
        attempt = runtime.submit("b", make_prompt(32253, 114+i), 512, tenant="b", ignore_eos=True)
        if runtime.cancel("b", old):
            raise RuntimeError("stale cancellation accepted")
        old = attempt
        state = runtime._requests["b"]
        lease = state.lease
        assert lease is not None
        try:
            runtime.submit("overflow", [1], 1, tenant="c")
        except CapacityError:
            pass
        else:
            raise RuntimeError("oversubscription accepted")
        while True:
            if runtime.next_request == "live":
                decode()
                continue
            if state.partial is not None and (state.offset, state.partial.layer) == (offset, layer):
                break
            if runtime.advance_batch():
                raise RuntimeError("missed interruption point")
        if len(lease.full_pages)*lease.pool.page_size != offset:
            raise RuntimeError("unfinished pages exposed")
        if mode == "cancel":
            if not runtime.cancel("b", attempt):
                raise RuntimeError("cancellation failed")
        elif mode == "timeout":
            # Deterministically expire at dispatch, independent of local clock speed.
            state.deadline = 0
            event, = runtime.advance_batch()
            if event.attempt_id != attempt or event.finish_reason != "timeout" or event.token_id is not None:
                raise RuntimeError("incorrect timeout")
        else:
            resume = runtime.prefill.advance

            def fail(*args: Any, **kwargs: Any) -> None:
                resume(*args, **kwargs)
                raise InjectedError

            with patch.object(runtime.prefill, "advance", fail):
                try:
                    runtime.advance_batch()
                except InjectedError:
                    pass
                else:
                    raise RuntimeError("injected fault suppressed")
        stats = runtime.stats()
        if (stats["active"] != 1 or stats["active_handles"] != 1 or lease.slot in lease.pool.caches
                or lease.slot in lease.pool.active or state.partial or runtime.cancel("b", attempt)):
            raise RuntimeError("incomplete cleanup")
        attempts.append(dict(mode=mode, offset=offset, layer=layer, slot=lease.slot,
                             survivor_outputs=len(outputs), stats=stats))
    replacement = runtime.submit("b", prompt, 1, tenant="c", ignore_eos=True, on_prefill=fresh.prefill)
    slot = runtime._requests["b"].lease.slot
    if any(row["slot"] != slot for row in attempts) or runtime.cancel("b", old):
        raise RuntimeError("slot was not safely reused")
    first = []
    while runtime.next_request:
        if runtime.next_request == "live":
            decode()
        else:
            with fresh.capture():
                for event in runtime.advance_batch():
                    if event.attempt_id != replacement or event.token_index or event.finish_reason != "length":
                        raise RuntimeError("incorrect replacement event")
                    first.append(event.token_id)
    check(live.report(outputs), control)
    if first != control["output_ids"][:1] or any(control[k] != v for k, v in fresh.prefill_report().items()):
        raise RuntimeError("replacement Prefill drift")
    return dict(interruptions=attempts, survivor_ids=len(outputs), replacement_first=first, stats=drained(runtime))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "config", "output"):
        parser.add_argument("--"+name, required=True, type=Path)
    parser.add_argument("--baselines", type=Path, default=Path(__file__).parent / "results/2026-12-14/m9")
    parser.set_defaults(context_tokens=32768)
    args = parser.parse_args()
    with load_model(args) as model:
        runtime = Qwen4Runtime(model, context_tokens=32768, token_budget=36864, prefill_slice_layers=4)
        data = interruptions(runtime, expected(args, 4096))
        data.update(model=args.model.name, layers=runtime.prefill_slice_layers)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()
