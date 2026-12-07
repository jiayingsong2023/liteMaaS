from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import DynamicCache, Qwen2ForCausalLM


@dataclass(frozen=True)
class GenerationResult:
    token_ids: tuple[int, ...]
    finish_reason: Literal["stop", "length"]


@torch.inference_mode()
def generate(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_ids: Collection[int],
    max_model_len: int = 4096,
    on_logits: Callable[[int, torch.Tensor], None] | None = None,
) -> GenerationResult:
    """Run prefill followed by single-token decode for one unpadded request."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("expected one non-empty prompt with shape [1, N]")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must be int64")
    if not 1 <= max_new_tokens <= 128:
        raise ValueError("max_new_tokens must be in [1, 128]")
    prompt_length = input_ids.shape[1]
    if prompt_length + max_new_tokens > min(max_model_len, model.config.max_position_embeddings):
        raise ValueError("prompt plus output limit exceeds the model context budget")

    cache = DynamicCache(config=model.config)
    positions = torch.arange(prompt_length + max_new_tokens - 1, device=input_ids.device)
    mask = torch.ones((1, positions.numel()), device=input_ids.device, dtype=torch.long)
    tokens: list[int] = []
    step_input = input_ids
    for index in range(max_new_tokens):
        start = 0 if index == 0 else prompt_length + index - 1
        end = prompt_length + index
        step_positions = positions[start:end]
        output = model(
            input_ids=step_input,
            attention_mask=mask[:, :end],
            position_ids=step_positions.unsqueeze(0),
            cache_position=step_positions,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
        logits = output.logits[:, -1, :]
        step_input = logits.argmax(dim=-1, keepdim=True)
        token = int(step_input.item())
        tokens.append(token)
        if on_logits is not None:
            on_logits(index, logits)
        if token in eos_token_ids:
            return GenerationResult(tuple(tokens), "stop")
    return GenerationResult(tuple(tokens), "length")
