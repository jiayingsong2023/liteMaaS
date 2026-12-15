"""Synthetic two-row M11 projection and paged attention measurements on gfx1151."""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
from statistics import median
from typing import Any

import torch

from mini_pd_engine.qwen4_batch import routed_projections
from mini_pd_engine.qwen4_int8 import _integer_matvec, _q8_grouped_matvec
from mini_pd_engine.qwen4_q8 import Q8Projection
from mini_pd_engine.qwen4_qsa import _indexed_split, indexed_attention


def measure(operation: Callable[[int, int], torch.Tensor], trials: int, repeats: int) -> dict[str, Any]:
    """Alternate equal work in two graphs, retain and check both outputs."""
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    outputs = []
    for graph, ranges in zip(graphs, [((0, 1), (1, 2)), ((0, 2),)], strict=True):
        with torch.cuda.stream(stream):
            for _ in range(3):
                for bounds in ranges:
                    operation(*bounds)
        with torch.cuda.graph(graph, stream=stream):
            outputs.append([operation(*bounds) for bounds in ranges])
    torch.cuda.current_stream().wait_stream(stream)
    for graph in graphs:
        graph.replay()
    if not torch.equal(torch.cat(outputs[0]).view(torch.int16), outputs[1][0].view(torch.int16)):
        raise RuntimeError("projection or attention differs from two scalar calls")
    samples: list[list[float]] = [[], []]
    for trial in range(trials):
        for mode in ((1, 0) if trial % 2 else (0, 1)):
            graph = graphs[mode]
            for _ in range(5):
                graph.replay()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(repeats):
                graph.replay()
            end.record()
            end.synchronize()
            samples[mode].append(1000 * start.elapsed_time(end) / repeats)
    return dict(equal_bits=True, scalar_us=samples[0], joint_us=samples[1],
                scalar_median_us=median(samples[0]), joint_median_us=median(samples[1]))


@torch.inference_mode()
def profile(trials: int, repeats: int) -> dict[str, Any]:
    if min(trials, repeats) < 1:
        raise ValueError("positive measurement counts required")
    rng = torch.Generator(device="cuda").manual_seed(117)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=rng)

    data: dict[str, Any] = dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
                                hip=torch.version.hip, trials=trials, repeats=repeats, seed=117)
    x = bf16(2, 2048)
    blocks = torch.randint(256, (16, 1024*8 + 2048*2, 144), dtype=torch.uint8, device="cuda", generator=rng)
    factors = blocks[..., :4].view(torch.float16)
    factors.copy_(torch.rand(factors.shape, device="cuda", generator=rng) / 8192)
    slots = torch.arange(16, dtype=torch.int32, device="cuda").reshape(2, 8)
    for name, ids in (("disjoint", slots), ("same", slots[:1].repeat(2, 1))):
        def moe(start: int, end: int) -> torch.Tensor:
            return routed_projections(x[start:end], blocks.flatten(1), ids[start:end], True)[0]

        data[name] = measure(moe, trials, repeats)
    for rows, width in ((12288, 2048), (2048, 4096)):
        layer = Q8Projection(
            torch.randint(-127, 128, (rows, width), device="cuda", dtype=torch.int8, generator=rng),
            torch.rand((rows, width//32), device="cuda", dtype=torch.float16, generator=rng)/8192,
        )
        layer.integer_activations = layer.wave_decode = True
        hidden = bf16(2, 1, width)

        def projection(start: int, end: int) -> torch.Tensor:
            return layer(hidden[start:end], global_cache=True, verify=end-start > 1)

        data[f"gdn_{width}_to_{rows}"] = measure(projection, trials, repeats)
    lengths = (3584, 32254)
    table = torch.randperm(4096, device="cuda", dtype=torch.int32, generator=rng).reshape(2, -1)
    query, kv = bf16(2, 16, 1, 256), bf16(2, 1, 2, 65536, 256)
    selected = torch.stack([torch.randperm(n, device="cuda", dtype=torch.int32, generator=rng)[:2051]
                            for n in lengths])
    position = torch.tensor(lengths, device="cuda") - 1

    def attention(start: int, end: int) -> torch.Tensor:
        return indexed_attention(query[start:end], *kv, selected[start:end], 0.0625,
                                 page_table=table[start:end] if end-start > 1 else table[start],
                                 logical_length=32768, position=position[start:end])

    data["paged_attention"] = measure(attention, trials, repeats)
    data["vgprs_spills"] = {
        fn.__name__: sorted({(k.n_regs, k.n_spills) for k in fn.device_caches[torch.cuda.current_device()][0].values()})
        for fn in (_integer_matvec, _q8_grouped_matvec, _indexed_split)
    }
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    report = profile(args.trials, args.repeats)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")
