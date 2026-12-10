from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Literal

import torch
from transformers import Cache, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from .paged_cache import PagedCache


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
def finish_prefill(
    model: Qwen2ForCausalLM,
    input_ids: torch.Tensor,
    cache: Cache,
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
def paged_decode_step(
    model: Qwen2ForCausalLM, input_ids: torch.Tensor, cache: PagedCache, start: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Qwen2 Decode for the executor's batch-one, unpadded, full-prefix path."""
    if input_ids.shape != (1, 1) or start < 1:
        raise ValueError("paged Decode requires one token and a nonempty prefix")

    backbone = model.model
    hidden = backbone.embed_tokens(input_ids)
    position = torch.full_like(input_ids, start)
    cos, sin = backbone.rotary_emb(hidden, position)
    for layer in backbone.layers:
        attn = layer.self_attn
        shape = (1, 1, -1, attn.head_dim)
        normalized = layer.input_layernorm(hidden)
        q = attn.q_proj(normalized).view(shape).transpose(1, 2)
        k = attn.k_proj(normalized).view(shape).transpose(1, 2)
        v = attn.v_proj(normalized).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        attention = cache.attend_decode(attn.layer_idx, q, k, v, attn.scaling)
        hidden = hidden + attn.o_proj(attention.reshape(1, 1, -1))
        hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))

    logits = model.lm_head(backbone.norm(hidden))[:, -1, :]
    return logits.argmax(dim=-1, keepdim=True), logits


@torch.inference_mode()
def append_prefill_chunk(
    model: Qwen2ForCausalLM, input_ids: torch.Tensor, cache: Cache, start: int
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
    from .executor import SharedExecutor

    validate_request(model, input_ids, max_new_tokens, max_model_len)
    executor = SharedExecutor(
        model, max_active_requests=1, max_model_len=input_ids.shape[1] + max_new_tokens,
    )
    executor.submit(
        input_ids, max_new_tokens=max_new_tokens, eos_token_ids=eos_token_ids, on_logits=on_logits,
    )
    tokens: list[int] = []
    while (event := executor.step()) is not None:
        tokens.append(event.token_id)
        if event.finish_reason is not None:
            return GenerationResult(tuple(tokens), event.finish_reason)
    raise RuntimeError("generation ended before a terminal token")
