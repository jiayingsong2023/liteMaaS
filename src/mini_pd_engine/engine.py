from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import DynamicCache, Qwen2ForCausalLM


FinishReason = Literal["stop", "length"]
LogitsCallback = Callable[[int, torch.Tensor], None]


@dataclass(frozen=True)
class GenerationResult:
    token_ids: tuple[int, ...]
    finish_reason: FinishReason


def validate_request(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    max_model_len: int,
) -> None:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("expected one non-empty prompt with shape [1, N]")
    if input_ids.dtype != torch.long:
        raise ValueError("input_ids must be int64")
    if not 1 <= max_new_tokens <= 128:
        raise ValueError("max_new_tokens must be in [1, 128]")
    if input_ids.shape[1] + max_new_tokens > min(max_model_len, model.config.max_position_embeddings):
        raise ValueError("prompt plus output limit exceeds the model context budget")


@torch.inference_mode()
def forward_step(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    cache: DynamicCache,
    start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    end = start + input_ids.shape[1]
    positions = torch.arange(start, end, device=input_ids.device)
    output = model(
        input_ids=input_ids,
        attention_mask=torch.ones((1, end), device=input_ids.device, dtype=torch.long),
        position_ids=positions.unsqueeze(0),
        cache_position=positions,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )
    logits = output.logits[:, -1, :]
    return logits.argmax(dim=-1, keepdim=True), logits


@torch.inference_mode()
def append_prefill_chunk(
    model: Qwen2ForCausalLM, input_ids: torch.Tensor, cache: DynamicCache, start: int
) -> None:
    """Append a non-final prompt slice without projecting or sampling logits."""
    end = start + input_ids.shape[1]
    positions = torch.arange(start, end, device=input_ids.device)
    model.model(
        input_ids=input_ids,
        attention_mask=torch.ones((1, end), device=input_ids.device, dtype=torch.long),
        position_ids=positions.unsqueeze(0),
        cache_position=positions,
        past_key_values=cache,
        use_cache=True,
    )


@torch.inference_mode()
def generate(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    eos_token_ids: Collection[int],
    max_model_len: int = 4096,
    on_logits: LogitsCallback | None = None,
) -> GenerationResult:
    """Run prefill followed by single-token decode for one unpadded request."""
    validate_request(model, input_ids, max_new_tokens, max_model_len)
    cache = DynamicCache(config=model.config)
    tokens: list[int] = []
    step_input = input_ids
    for index in range(max_new_tokens):
        start = int(cache.get_seq_length())
        step_input, logits = forward_step(model, step_input, cache, start)
        token = int(step_input.item())
        tokens.append(token)
        if on_logits is not None:
            on_logits(index, logits)
        if token in eos_token_ids:
            return GenerationResult(tuple(tokens), "stop")
    return GenerationResult(tuple(tokens), "length")
