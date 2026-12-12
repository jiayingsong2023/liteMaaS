"""Benchmark grouped GDN Q8 weight reads on gfx1151."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from mini_pd_engine.qwen4_int8 import _q8_grouped_matvec, quantize_q8_projection_input


def probe(rows: int, width: int, rounds: int, device: torch.device) -> dict[str, object]:
    random = torch.Generator(device=device).manual_seed(rows)
    weights = [
        (
            torch.randint(-128, 128, (rows, width), dtype=torch.int8, device=device, generator=random)
            .view(torch.uint32),
            (torch.randn((rows, width // 32), device=device, generator=random) * 0.003).half(),
        )
        for _ in range(16)
    ]
    inputs = [quantize_q8_projection_input(
        torch.randn((1, width), dtype=torch.bfloat16, device=device, generator=random),
    ) for _ in range(4)]
    output = torch.empty(rows, dtype=torch.bfloat16, device=device)
    launch = _q8_grouped_matvec[(rows // 2,)]
    registers: dict[str, int] = {}
    for dtype, bits in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
        expected = torch.empty(rows, dtype=dtype, device=device)
        actual = torch.empty_like(expected)
        for codes, scales in inputs:
            default = launch(*weights[0], codes, scales, expected, width, rows, "", num_warps=4)
            candidate = launch(*weights[0], codes, scales, actual, width, rows, ".cg", num_warps=4)
            if not torch.equal(expected.view(bits), actual.view(bits)):
                raise RuntimeError(f"GDN Q8 weight cache hint changed {dtype} bits at {rows} × {width}")
        registers.update(default=default.n_regs, cg=candidate.n_regs)

    modes = (("default", ""), ("cg", ".cg"))
    samples: dict[str, list[float]] = {name: [] for name, _ in modes}
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for block in range(rounds):
        for name, hint in modes if block % 2 == 0 else modes[::-1]:
            start.record()
            for index, (matrix, factors) in enumerate(weights):
                codes, scales = inputs[index % len(inputs)]
                launch(matrix, factors, codes, scales, output, width, rows, hint, num_warps=4)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / len(weights))
    return {
        "rows": rows, "width": width, "weight_buffers": len(weights), "input_vectors": len(inputs),
        "registers": registers, "samples_us": samples,
        "medians_us": {name: median(values) for name, values in samples.items()},
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=16)
    args = parser.parse_args()
    if (args.rounds < 1 or not torch.version.hip or not torch.cuda.is_available()
            or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1151"):
        parser.error("use positive rounds with a visible gfx1151 GPU")
    device = torch.device("cuda", 0)
    results = [probe(rows, width, args.rounds, device) for rows, width in ((12288, 2048), (2048, 4096))]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
