from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from threading import get_ident
from uuid import uuid4

import torch
from transformers import DynamicCache, Qwen2ForCausalLM

from .cache import CacheManager, CacheRef
from .engine import FinishReason, LogitsCallback, forward_step, validate_request


class CapacityError(RuntimeError):
    """An active request or KV reservation would exceed the configured budget."""


@dataclass(frozen=True)
class TokenEvent:
    request_id: str
    token_id: int
    token_index: int
    finish_reason: FinishReason | None


@dataclass(frozen=True)
class RuntimeStats:
    prefill_steps: int
    decode_steps: int
    handoffs: int
    active_requests: int
    active_caches: int
    reserved_kv_bytes: int
    network_kv_bytes: int


@dataclass
class _Request:
    input_ids: torch.Tensor
    max_new_tokens: int
    eos_token_ids: frozenset[int]
    reserved_bytes: int
    stop_on: Callable[[tuple[int, ...]], bool] | None
    on_logits: LogitsCallback | None
    defer_decode: bool
    parked: bool = False
    tokens: list[int] = field(default_factory=list)
    ref: CacheRef | None = None


class SharedExecutor:
    """Drive one model on the owning thread and emit at most one event per step."""

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        *,
        max_active_requests: int = 4,
        max_decode_burst: int = 2,
        max_model_len: int = 4096,
        cache_budget_bytes: int | None = None,
        eager_first_token: bool = False,
    ) -> None:
        if min(max_active_requests, max_decode_burst, max_model_len) < 1:
            raise ValueError("queue, scheduling and context limits must be positive")
        config = model.config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self._bytes_per_token = (
            2 * config.num_hidden_layers * config.num_key_value_heads * head_dim
            * next(model.parameters()).element_size()
        )
        self._model = model.eval()
        self._max_active_requests = max_active_requests
        self._max_decode_burst = max_decode_burst
        self._max_model_len = min(max_model_len, config.max_position_embeddings)
        self._budget = cache_budget_bytes
        if self._budget is None:
            self._budget = max_active_requests * self._max_model_len * self._bytes_per_token
        if self._budget < 1:
            raise ValueError("cache_budget_bytes must be positive")

        self._eager_first_token = eager_first_token
        self._owner_thread = get_ident()
        self._in_step = False
        self._cache = CacheManager("shared")
        self._requests: dict[str, _Request] = {}
        self._prefill: deque[str] = deque()
        self._decode: deque[str] = deque()
        self._reserved = 0
        self._decode_burst = 0
        self._prefill_steps = 0
        self._decode_steps = 0
        self._handoffs = 0

    def _require_owner(self) -> None:
        if get_ident() != self._owner_thread:
            raise RuntimeError("SharedExecutor must be driven on its owning thread")
        if self._in_step:
            raise RuntimeError("SharedExecutor cannot be re-entered during a model step")

    def submit(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int,
        eos_token_ids: Collection[int],
        stop_on: Callable[[tuple[int, ...]], bool] | None = None,
        on_logits: LogitsCallback | None = None,
        defer_decode: bool = False,
    ) -> str:
        self._require_owner()
        validate_request(self._model, input_ids, max_new_tokens, self._max_model_len)
        if input_ids.device != self._model.device:
            raise ValueError("prompt and model must be on the same device")
        reservation = (input_ids.shape[1] + max_new_tokens) * self._bytes_per_token
        if len(self._requests) >= self._max_active_requests:
            raise CapacityError("the active request limit has been reached")
        if self._reserved + reservation > self._budget:
            raise CapacityError("the KV cache budget would be exceeded")
        request_id = uuid4().hex
        self._requests[request_id] = _Request(
            input_ids.clone(), max_new_tokens, frozenset(eos_token_ids),
            reservation, stop_on, on_logits, defer_decode,
        )
        self._reserved += reservation
        self._prefill.append(request_id)
        return request_id

    def _release(self, request_id: str) -> None:
        request = self._requests.pop(request_id)
        if request.ref is not None:
            self._cache.release(request.ref)
        self._reserved -= request.reserved_bytes

    def _handoff(self, request_id: str, request: _Request) -> None:
        assert request.ref is not None
        request.ref = self._cache.handoff(request.ref, transfer_id=request_id)
        self._handoffs += 1

    def parked_ref(self, request_id: str) -> CacheRef:
        """Return the committed handle while the decode task remains parked."""
        self._require_owner()
        request = self._requests.get(request_id)
        if request is None or not request.parked or request.ref is None:
            raise ValueError("request is not waiting to resume decode")
        return request.ref

    def resume_decode(self, request_id: str) -> None:
        """Publish the decode task for a request parked after prefill."""
        self._require_owner()
        request = self._requests.get(request_id)
        if request is None or not request.parked:
            raise ValueError("request is not waiting to resume decode")
        self._decode.append(request_id)
        request.parked = False

    def cancel(self, request_id: str) -> bool:
        self._require_owner()
        request = self._requests.get(request_id)
        if request is None:
            return False
        if not request.parked:
            queue = self._prefill if request.ref is None else self._decode
            queue.remove(request_id)
        self._release(request_id)
        return True

    def stats(self) -> RuntimeStats:
        self._require_owner()
        return RuntimeStats(
            self._prefill_steps, self._decode_steps, self._handoffs, len(self._requests),
            self._cache.active_count, self._reserved, network_kv_bytes=0,
        )

    @torch.inference_mode()
    def step(self) -> TokenEvent | None:
        self._require_owner()
        if not self._prefill and not self._decode:
            return None
        decode = bool(self._decode) and (
            not self._prefill or self._decode_burst < self._max_decode_burst
        )
        if decode:
            request_id = self._decode.popleft()
            self._decode_burst += 1
        else:
            request_id = self._prefill.popleft()
            self._decode_burst = 0
        request = self._requests[request_id]

        self._in_step = True
        try:
            if request.ref is None:
                cache = DynamicCache(config=self._model.config)
            else:
                if request.ref.owner == "prefill":
                    self._handoff(request_id, request)
                cache = self._cache.get(request.ref, owner="decode")
            request.input_ids, logits = forward_step(
                self._model, request.input_ids, cache, int(cache.get_seq_length())
            )
            token = int(request.input_ids.item())
            if decode:
                self._decode_steps += 1
            else:
                self._prefill_steps += 1
                request.ref = self._cache.store(request_id, uuid4().hex, cache)

            request.tokens.append(token)
            if request.on_logits is not None:
                request.on_logits(len(request.tokens) - 1, logits)
            reason: FinishReason | None = None
            if token in request.eos_token_ids or (
                request.stop_on is not None and request.stop_on(tuple(request.tokens))
            ):
                reason = "stop"
            elif len(request.tokens) == request.max_new_tokens:
                reason = "length"
            event = TokenEvent(request_id, token, len(request.tokens), reason)
            if reason is not None:
                self._release(request_id)
            elif not decode and request.defer_decode:
                self._handoff(request_id, request)
                request.parked = True
            else:
                if not decode and not self._eager_first_token:
                    self._handoff(request_id, request)
                self._decode.append(request_id)
            return event
        except BaseException as error:
            if request.input_ids.is_cuda:
                try:
                    torch.cuda.current_stream(request.input_ids.device).synchronize()
                except RuntimeError as sync_error:
                    error.add_note(f"GPU stream synchronization failed: {sync_error}")
            if request_id in self._requests:
                self._release(request_id)
            raise
        finally:
            self._in_step = False
