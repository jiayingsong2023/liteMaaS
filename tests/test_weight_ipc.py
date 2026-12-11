import fcntl
import os

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from mini_pd_engine import weight_ipc


def tiny_qwen() -> Qwen2ForCausalLM:
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
    )).eval()


def test_weight_layout_and_tied_binding_match_logits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weight_ipc, "MAX_SLAB_BYTES", 2048)
    source = tiny_qwen().to(torch.bfloat16)
    target = tiny_qwen().to(torch.bfloat16)
    layout = weight_ipc.weight_layout(target)
    assert len(layout.sizes) > 1 and max(layout.sizes) <= 1024
    assert layout.identity() == weight_ipc.weight_layout(source).identity()
    tied = next(p for p in layout.parameters if len(p.names) > 1)
    assert tied.names == ("model.embed_tokens.weight", "lm_head.weight")
    for index in range(len(layout.sizes)):
        ranges = [(p.offset, p.offset + source.get_parameter(p.names[0]).numel())
                  for p in layout.parameters if p.slab == index]
        assert all(start % 128 == 0 and end <= layout.sizes[index] for start, end in ranges)
        assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))

    views = [torch.empty(n, dtype=torch.bfloat16) for n in layout.sizes]
    with torch.inference_mode():
        for entry in layout.parameters:
            data = source.get_parameter(entry.names[0])
            views[entry.slab][entry.offset:entry.offset + data.numel()].copy_(data.flatten())
        weight_ipc.bind_weights(target, layout, views)
        assert target.lm_head.weight is target.model.embed_tokens.weight
        for entry in layout.parameters:
            parameter = target.get_parameter(entry.names[0])
            assert parameter.data_ptr() == views[entry.slab].data_ptr() + 2 * entry.offset
            assert not parameter.requires_grad
        inputs = torch.tensor([[1, 2, 3]])
        torch.testing.assert_close(target(inputs).logits, source(inputs).logits, atol=0, rtol=0)


def test_unsealed_and_empty_manifests_fail_before_loading_a_model() -> None:
    fd = os.memfd_create("test-weights", os.MFD_ALLOW_SEALING)
    try:
        weights = weight_ipc.WeightSlabs(torch.device("cpu"))
        with pytest.raises(ValueError, match="sealed"):
            weights.load(None, fd)
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, weight_ipc._SEALS)
        with pytest.raises(ValueError, match="size"):
            weights.load(None, fd)
    finally:
        os.close(fd)
