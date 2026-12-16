from collections import deque
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from threading import get_ident
from uuid import uuid4

import torch
from transformers import DynamicCache, Qwen2ForCausalLM

from . import CapacityError
from .cache import CacheManager, CacheRef
from .engine import (
    FinishReason, LogitsCallback, append_prefill_chunk, finish_prefill, paged_decode_step, validate_request,
)
from .paged_cache import DEFAULT_BLOCK_SIZE, BlockPool, PagedCache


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
    prefill_chunks: int = 0
    free_kv_blocks: int = 0
    paged_decode_steps: int = 0


@dataclass(frozen=True)
class KVLayout:
    num_layers: int
    num_key_value_heads: int
    head_dim: int
    dtype: torch.dtype

    @classmethod
    def from_model(cls, model: Qwen2ForCausalLM) -> "KVLayout":
        config = model.config
        head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        return cls(config.num_hidden_layers, config.num_key_value_heads, head_dim, model.dtype)


@dataclass(frozen=True)
class _ImportReservation:
    prompt_len: int
    max_new_tokens: int
    reserved_bytes: int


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
        prefill_only: bool = False,
        prefill_chunk_tokens: int | None = None,
        token_budget: int | None = None,
        kv_block_size: int = DEFAULT_BLOCK_SIZE,
        prefill_cache_factory: Callable[[int], PagedCache] | None = None,
        externally_held_bytes: Callable[[], int] | None = None,
    ) -> None:
        if min(max_active_requests, max_decode_burst, max_model_len) < 1:
            raise ValueError("queue, scheduling and context limits must be positive")
        config = model.config
        parameter = next(model.parameters())
        self._kv_layout = KVLayout.from_model(model)
        head_dim = self._kv_layout.head_dim
        self._bytes_per_token = (
            2 * config.num_hidden_layers * config.num_key_value_heads * head_dim
            * parameter.element_size()
        )
        self._model = model.eval()
        self._max_active_requests = max_active_requests
        self._max_decode_burst = max_decode_burst
        self._max_model_len = min(max_model_len, config.max_position_embeddings)
        if not 1 <= kv_block_size <= 4096:
            raise ValueError("kv_block_size must be in [1, 4096]")
        if any(layer != "full_attention" for layer in config.layer_types):
            raise ValueError("paged KV requires full-attention layers")
        self._kv_block_size = kv_block_size
        if parameter.device.type != "cpu" and (
            head_dim != 64 or self._max_model_len > 4096
            or not torch.version.hip or parameter.device.type != "cuda" or parameter.dtype != torch.bfloat16
        ):
            raise ValueError("GPU Decode requires ROCm BF16, 64 channels per head and context <= 4096")
        if prefill_chunk_tokens is not None and prefill_chunk_tokens < 1:
            raise ValueError("prefill_chunk_tokens must be positive")
        if token_budget is not None and token_budget < 1:
            raise ValueError("token_budget must be positive")
        self._prefill_limit = min(
            value for value in (self._max_model_len, prefill_chunk_tokens, token_budget)
            if value is not None
        )
        if token_budget is not None:
            self._max_decode_burst = min(max_decode_burst, token_budget)
        self._budget = cache_budget_bytes
        if self._budget is None:
            self._budget = max_active_requests * self._reservation_bytes(self._max_model_len)
        if self._budget < 1:
            raise ValueError("cache_budget_bytes must be positive")
        block_bytes = kv_block_size * self._bytes_per_token
        self._pool = BlockPool(
            capacity=self._budget // block_bytes, block_size=kv_block_size,
            num_layers=config.num_hidden_layers, num_kv_heads=config.num_key_value_heads,
            head_dim=head_dim, dtype=parameter.dtype, device=parameter.device,
        )

        self._eager_first_token = eager_first_token
        self._prefill_only = prefill_only
        self._prefill_cache_factory = prefill_cache_factory
        self._externally_held_bytes = externally_held_bytes
        self._owner_thread = get_ident()
        self._in_step = False
        self._cache = CacheManager("shared")
        self._requests: dict[str, _Request] = {}
        self._pending_imports: dict[str, _ImportReservation] = {}
        self._prefill: deque[str] = deque()
        self._decode: deque[str] = deque()
        self._reserved = 0
        self._decode_burst = 0
        self._prefill_steps = 0
        self._prefill_chunks = 0
        self._decode_steps = 0
        self._handoffs = 0

    def _require_owner(self) -> None:
        if get_ident() != self._owner_thread:
            raise RuntimeError("SharedExecutor must be driven on its owning thread")
        if self._in_step:
            raise RuntimeError("SharedExecutor cannot be re-entered during a model step")

    @property
    def kv_bytes_per_token(self) -> int:
        return self._bytes_per_token

    @property
    def max_model_len(self) -> int:
        return self._max_model_len

    @property
    def kv_layout(self) -> KVLayout:
        return self._kv_layout

    @property
    def free_kv_blocks(self) -> int:
        self._require_owner()
        if self._externally_held_bytes is not None:
            available = self._budget - self._reserved - self._externally_held_bytes()
            return max(0, available) // (self._kv_block_size * self._bytes_per_token)
        return self._pool.free_blocks

    @property
    def kv_block_size(self) -> int:
        return self._pool.block_size

    def _reservation_bytes(self, tokens: int) -> int:
        size = self._kv_block_size
        return ((tokens + size - 1) // size) * size * self._bytes_per_token

    def _check_capacity(self, requested_bytes: int) -> None:
        if len(self._requests) + len(self._pending_imports) >= self._max_active_requests:
            raise CapacityError("the active request limit has been reached")
        external = 0 if self._externally_held_bytes is None else self._externally_held_bytes()
        if self._reserved + external + requested_bytes > self._budget:
            raise CapacityError("the KV cache budget would be exceeded")

    def reserve_import(self, prompt_len: int, max_new_tokens: int) -> str:
        """Reserve room for one incoming cache and its subsequent Decode steps."""
        self._require_owner()
        if prompt_len < 1 or not 2 <= max_new_tokens <= 128:
            raise ValueError("an import requires a non-empty prompt and at least two output tokens")
        if prompt_len + max_new_tokens > self._max_model_len:
            raise ValueError("prompt plus output limit exceeds the model context budget")
        reserved_bytes = self._reservation_bytes(prompt_len + max_new_tokens)
        self._check_capacity(reserved_bytes)
        reservation_id = uuid4().hex
        self._pending_imports[reservation_id] = _ImportReservation(
            prompt_len, max_new_tokens, reserved_bytes
        )
        self._reserved += reserved_bytes
        return reservation_id

    def cancel_import(self, reservation_id: str) -> bool:
        self._require_owner()
        reservation = self._pending_imports.pop(reservation_id, None)
        if reservation is None:
            return False
        self._reserved -= reservation.reserved_bytes
        return True

    def install_import(
        self,
        reservation_id: str,
        cache: DynamicCache | Callable[[int, int], PagedCache],
        first_token_id: int,
        eos_token_ids: Collection[int],
    ) -> CacheRef:
        """Commit a materialized destination cache as a parked Decode request."""
        self._require_owner()
        reservation = self._pending_imports.get(reservation_id)
        if reservation is None:
            raise ValueError("cache import reservation is not active")
        eos = frozenset(eos_token_ids)
        if not 0 <= first_token_id < self._model.config.vocab_size or first_token_id in eos:
            raise ValueError("import requires a valid, nonterminal first token")
        layout = self._kv_layout
        shape = (1, layout.num_key_value_heads, reservation.prompt_len, layout.head_dim)
        device = self._model.device
        allowed_devices = {device, torch.device("cpu")}
        if not callable(cache) and (not isinstance(cache, DynamicCache) or len(cache.layers) != layout.num_layers
                or any(layer.is_sliding for layer in cache.layers)
                or any(tensor is None or tensor.shape != shape or tensor.dtype != layout.dtype
                       or tensor.device not in allowed_devices
                       for layer in cache.layers for tensor in (layer.keys, layer.values))):
            raise ValueError("imported cache does not match the reservation or executor KV layout")

        request = _Request(
            input_ids=torch.tensor([[first_token_id]], dtype=torch.long, device=device),
            max_new_tokens=reservation.max_new_tokens,
            eos_token_ids=eos,
            reserved_bytes=reservation.reserved_bytes,
            stop_on=None,
            on_logits=None,
            defer_decode=False,
            parked=True,
            tokens=[first_token_id],
        )
        total = reservation.prompt_len + reservation.max_new_tokens
        if callable(cache):
            paged = cache(total, reservation.prompt_len)
        else:
            paged = PagedCache(self._pool, total)
            try:
                for index, layer in enumerate(cache.layers):
                    paged.append_layer(index, layer.keys, layer.values)
            except BaseException:
                paged.close()
                raise
        source = self._cache.store(reservation_id, uuid4().hex, paged)
        try:
            destination = self._cache.handoff(source, transfer_id=reservation_id)
        except BaseException:
            self._cache.release(source)
            raise
        request.ref = destination
        self._requests[reservation_id] = request
        del self._pending_imports[reservation_id]
        return destination

    def export_cache(self, request_id: str) -> PagedCache:
        """Borrow a parked source allocation while its Decode task is suspended."""
        ref = self.parked_ref(request_id)
        cache = self._cache.get(ref, owner=ref.owner)
        assert isinstance(cache, PagedCache)
        return cache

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
        if self._prefill_only and not defer_decode:
            raise ValueError("a prefill-only executor requires a deferred request")
        validate_request(self._model, input_ids, max_new_tokens, self._max_model_len)
        if input_ids.device != self._model.device:
            raise ValueError("prompt and model must be on the same device")
        reservation = self._reservation_bytes(input_ids.shape[1] + max_new_tokens)
        self._check_capacity(reservation)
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
        """Return the handle while the request is parked after prefill or import."""
        self._require_owner()
        request = self._requests.get(request_id)
        if request is None or not request.parked or request.ref is None:
            raise ValueError("request is not waiting to resume decode")
        return request.ref

    def resume_decode(self, request_id: str) -> None:
        """Publish the decode task for a request parked after prefill."""
        self._require_owner()
        request = self._requests.get(request_id)
        if (request is None or not request.parked or request.ref is None
                or request.ref.owner != "decode"):
            raise ValueError("request is not waiting to resume decode")
        self._decode.append(request_id)
        request.parked = False

    def cancel(self, request_id: str) -> bool:
        self._require_owner()
        request = self._requests.get(request_id)
        if request is None:
            return False
        if not request.parked:
            queue = self._decode if request.tokens else self._prefill
            queue.remove(request_id)
        self._release(request_id)
        return True

    def stats(self) -> RuntimeStats:
        self._require_owner()
        return RuntimeStats(
            self._prefill_steps, self._decode_steps, self._handoffs,
            len(self._requests) + len(self._pending_imports), self._cache.active_count,
            self._reserved, network_kv_bytes=0, prefill_chunks=self._prefill_chunks,
            free_kv_blocks=self.free_kv_blocks,
            paged_decode_steps=self._decode_steps,
        )

    def has_work(self) -> bool:
        """Return whether a prompt slice or decode token is ready to run."""
        self._require_owner()
        return bool(self._prefill or self._decode)

    def step(self) -> TokenEvent | None:
        """Advance to the next token event or until no work can run."""
        while self.has_work():
            event = self.advance()
            if event is not None:
                return event
        return None

    @property
    def prefill_chunk_limit(self) -> int:
        return self._prefill_limit

    @property
    def decode_burst_limit(self) -> int:
        return self._max_decode_burst

    @torch.inference_mode()
    def advance(self) -> TokenEvent | None:
        """Run one GPU work item. Partial Prefill advances without a token event."""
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
            if decode:
                assert request.ref is not None
                if request.ref.owner == "prefill":
                    self._handoff(request_id, request)
                cache = self._cache.get(request.ref, owner="decode")
                step_input = request.input_ids
                start = int(cache.get_seq_length())
            else:
                if request.ref is None:
                    limit = request.input_ids.shape[1] + request.max_new_tokens
                    cache = (self._prefill_cache_factory(limit) if self._prefill_cache_factory is not None
                             else PagedCache(self._pool, limit))
                    request.ref = self._cache.store(request_id, uuid4().hex, cache)
                else:
                    cache = self._cache.get(request.ref, owner="prefill")
                start = int(cache.get_seq_length())
                end = start + self._prefill_limit
                step_input = request.input_ids[:, start:end]
                if end < request.input_ids.shape[1]:
                    append_prefill_chunk(self._model, step_input, cache, start)
                    if step_input.is_cuda:
                        torch.cuda.current_stream(step_input.device).synchronize()
                    self._prefill_chunks += 1
                    self._prefill.append(request_id)
                    return None
            if decode:
                assert isinstance(cache, PagedCache)
                request.input_ids, logits = paged_decode_step(self._model, step_input, cache, start)
            else:
                request.input_ids, logits = finish_prefill(self._model, step_input, cache, start)
            token = int(request.input_ids.item())
            if decode:
                self._decode_steps += 1
            else:
                self._prefill_steps += 1
                self._prefill_chunks += 1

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
                if not self._prefill_only:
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
