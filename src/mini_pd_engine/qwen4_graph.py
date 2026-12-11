"""HIP Graph replay for fixed-shape, stateless Qwen4 Decode blocks."""

from typing import Any

import torch
from torch import nn


class DecodeBlockGraph(nn.Module):
    """Replay on one stream. Each block is called once per token."""

    @torch.inference_mode()
    def __init__(
        self, block: nn.Module, shape: tuple[int, ...], device: torch.device, stream: torch.cuda.Stream,
    ) -> None:
        super().__init__()
        self.block = block
        self.input = torch.zeros(shape, device=device, dtype=torch.bfloat16)
        self.graph = torch.cuda.CUDAGraph()
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            for _ in range(2):
                block(self.input)
        current.wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = block(self.input)
        current.wait_stream(stream)

    def forward(self, x: torch.Tensor) -> Any:
        if (self.training or torch.is_grad_enabled() or x.shape != self.input.shape
                or x.dtype != self.input.dtype or x.device != self.input.device):
            return self.block(x)
        self.input.copy_(x)
        self.graph.replay()
        if isinstance(self.output, tuple):
            mixed, _, injection = self.output
            return mixed, x, injection
        return self.output
