"""Isolated HIP graph probes for Qwen4-35B-A3B Decode with resident weights."""

from collections.abc import Callable
from statistics import median

import torch
from torch import nn

from mini_pd_engine.qwen4 import PackedExpertCache, ReferenceModel
from mini_pd_engine.qwen4_int8 import integer_projection, integer_q8_projection
from mini_pd_engine.qwen4_q4k import resident_routing
from mini_pd_engine.qwen4_sparse_graph import finish_mlp


def replay_ms(call: Callable[[], object], repeats: int) -> float:
    """Measure the full layer sweep without Python launch overhead."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    graph.replay()
    times = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    times[0].record()
    for event in times[1:]:
        graph.replay()
        event.record()
    times[-1].synchronize()
    return median(a.elapsed_time(b) for a, b in zip(times[:-1], times[1:], strict=True))


@torch.inference_mode()
def profile_traffic(model: ReferenceModel, rounds: int) -> dict[str, object]:
    """Use fixed synthetic activations and actual model weights across all layers."""
    if rounds < 1:
        raise ValueError("expected positive profiling rounds")
    layers = model.model.model.layers
    packed = model.experts
    if (not isinstance(packed, PackedExpertCache) or packed.resident_experts != 256
            or packed.slab.shape != (40 * 256, 1769472) or len(layers) != 40
            or model.model.model.config.num_experts_per_tok != 8):
        raise ValueError("expected the resident 40-layer Q4_K model with eight routes")
    device = packed.slab.device
    rng = torch.Generator(device=device).manual_seed(113)

    def sample(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=rng)

    x, z, gate_up = sample(1, 1, 2048), sample(1, 1, 4096), sample(8, 1024)
    injections = [(sample(1, 1, 8192), sample(1, 1, 4)) for _ in layers]
    routes = [resident_routing(layer.mlp.gate(x.view(1, -1))[2], i * 256) for i, layer in enumerate(layers)]
    gdn = [layer.linear_attn for layer in layers if hasattr(layer, "linear_attn")]
    gdn_out = [a.reference.out_proj for a in gdn]
    qsa_out = [layer.self_attn.reference.o_proj for layer in layers if hasattr(layer, "self_attn")]
    slab = packed.slab
    gate_result, down_result = torch.empty_like(gate_up), x.new_empty((8, 2048))
    gate_bytes = 1024 * 2048 // 256 * 144

    def project(projections: list[nn.Module], wave: bool, *, check: bool = False) -> list[torch.Tensor]:
        outputs = []
        for p in projections:
            y = x.new_empty((1, 2048), dtype=torch.float32 if check else x.dtype)
            integer_q8_projection(z, p.codes, p.scales, y, wave=wave,
                                  group_weight_cache=".cg" if projections is gdn_out else p.group_weight_cache)
            outputs.append(y)
        return outputs

    def mlp(fuse: bool) -> list[torch.Tensor]:
        return [finish_mlp(layer, x, *args, fuse=fuse) for layer, args in zip(layers, injections, strict=True)]

    def compare(fn: Callable[[bool], list[torch.Tensor]]) -> None:
        for old, new in zip(fn(False), fn(True), strict=True):
            if not torch.equal(old.view(torch.uint8), new.view(torch.uint8)):
                raise RuntimeError("isolated output bits changed")

    def measure(size: int | None, fn: Callable[[bool], object], paired: bool = False) -> dict[str, object]:
        samples: list[list[float]] = [[], []]
        for i in range(rounds):
            order = (True, False) if i % 2 else (False, True)
            for enabled in order if paired else (False,):
                samples[enabled].append(round(replay_ms(lambda: fn(enabled), 17), 4))
        return {"weight_bytes": size, "control_ms": samples[0], "candidate_ms": samples[1]}

    hits = packed.hits
    try:
        compare(lambda v: project(gdn_out, v, check=True))
        compare(lambda v: project(qsa_out, v, check=True))
        compare(mlp)
        cases = {
            "gdn_input": measure(len(gdn) * 12288 * 2048 * 34 // 32,
                                 lambda _: [a.joined(x, global_cache=True) for a in gdn]),
            "gdn_out": measure(len(gdn_out) * 2048 * 4096 * 34 // 32, lambda v: project(gdn_out, v), True),
            "qsa_out": measure(len(qsa_out) * 2048 * 4096 * 34 // 32, lambda v: project(qsa_out, v), True),
            "moe_gate_up": measure(40 * 8 * gate_bytes, lambda _: [
                integer_projection(x, slab, route, gate_result, tune_rows=True) for route in routes]),
            "moe_down": measure(40 * 8 * 2048 * 512 // 256 * 144, lambda _: [
                integer_projection(gate_up, slab, route, down_result, offset=gate_bytes,
                                   shared=False, fused_swiglu=True, tune_rows=True) for route in routes]),
            "mlp_hc_and_residuals": measure(None, mlp, True),
        }
    finally:
        packed.hits = hits
    return {
        "seed": 113, "device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
        "hip": torch.version.hip, "replays_per_median": 17, "rounds": rounds,
        "isolated_equal": ["gdn_out_fp32", "qsa_out_fp32", "mlp_hc_and_residuals_bf16"], "cases": cases,
    }
