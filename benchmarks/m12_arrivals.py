"""Open-loop M12 traces and independent controls for the additional prompt recipes."""

from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from m12_controls import CASES, LIMIT, arguments, metadata
from m9_baseline import load_model, make_prompt
from run_m11 import trial
from mini_pd_engine.qwen4_runtime import Qwen4Runtime


# (length, greedy outputs). Fork the same 2,048-token prefix with independent suffixes.
FORKS = [(2113, 192), (3073, 128), (3583, 160), (2561, 96),
         (3073, 128), (2113, 160), (2561, 96), (3583, 128)]
EXTRA = {f"branch{i}": recipe for i, recipe in enumerate(FORKS)} | {"chat": (1024, 64), "doc": (4096, 96)}


def recipe(name: str) -> tuple[list[int], int]:
    if name in CASES:
        return make_prompt(*CASES[name]), LIMIT
    length, limit = EXTRA[name]
    if name.startswith("branch"):
        return make_prompt(2048, 501) + make_prompt(length-2048, 601+int(name[6:])), limit
    return make_prompt(length, 701 if name == "chat" else 702), limit


def plan(slots: int, scenario: str) -> dict[str, tuple[int, str]]:
    """Return the dispatch-independent arrival time in ms and tenant of each request."""
    if slots not in (4, 8):
        raise ValueError("expected 4 or 8 slots")
    if scenario == "late":
        return {f"s{i}": (0, str(i)) for i in range(slots-1)} | {"long": (9000 if slots == 4 else 26000, "doc")}
    if scenario == "burst":
        return {f"branch{i}": (1500*(i//4), str(i%4)) for i in range(8)} | {
            "chat": (12000, "0"), "doc": (12000, "1")}
    raise ValueError("unknown trace")


def digest(name: str) -> str:
    return sha256(json.dumps(recipe(name)).encode()).hexdigest()


def references(path: Path, extra: Path, environment: dict[str, Any]) -> dict[str, Any]:
    base, added = json.loads(path.read_bytes()), json.loads(extra.read_bytes())
    if (base["environment"] != environment or added["environment"] != environment
            or added["recipes"] != {k: digest(k) for k in EXTRA} or set(added["controls"]) != set(EXTRA)):
        raise ValueError("control configuration or input mismatch")
    return base["controls"] | added["controls"]


def main() -> None:
    args = arguments(__doc__)
    controls: dict[str, Any] = {}
    with load_model(args) as model:
        runtime = Qwen4Runtime(model, context_tokens=32768, max_active=1, paged=False)
        for name in EXTRA:
            prompt, limit = recipe(name)
            _, result = trial(runtime, {name: prompt}, limit, batch=False, audit=True)
            controls.update(result)
            print(name, len(prompt), limit, flush=True)
    data = dict(environment=metadata(args), recipes={k: digest(k) for k in EXTRA}, controls=controls)
    args.output.write_text(json.dumps(data, indent=2)+"\n")


if __name__ == "__main__":
    main()
