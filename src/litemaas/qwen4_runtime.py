"""Single-owner Qwen4 engine with scalar and joint generation."""

from __future__ import annotations

from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from threading import get_ident
from time import monotonic, perf_counter_ns
from typing import TYPE_CHECKING, Any, Literal, Protocol
from uuid import uuid4

import torch

from . import CapacityError
from .cache import CacheManager, CacheRef
from .qwen4 import ReferenceModel
from .qwen4_batch import BatchedDecode
from .qwen4_graph import SegmentedDecode, ShortQSAWorkspace
from .qwen4_memory import Layout, Lease, Qwen4Memory

if TYPE_CHECKING:
    from .qwen4_litecache import LiteCache
    from .qwen4_paged import PrefillSlice


class StateConnector(Protocol):
    """One outstanding handoff. Sender retains storage until release completes."""

    def publish(self, cache: Any, history: list[int], first_token: int) -> int: ...
    def receive(self) -> tuple[Any, list[int], int, int]: ...
    def release(self) -> None: ...


class LocalConnector:
    """Transfer a versioned CacheRef, without copying tensors or using IPC."""

    def __init__(self, manager: CacheManager, request_id: str, attempt_id: str) -> None:
        self.manager = manager
        self.request_id = request_id
        self.attempt_id = attempt_id
        self.ref: CacheRef | None = None
        self._payload: tuple[list[int], int] | None = None
        self._released = False

    def publish(self, cache: Any, history: list[int], first_token: int) -> int:
        if self.ref or self._released:
            raise ValueError("handoff already published or released")
        self.ref = self.manager.store(self.request_id, self.attempt_id, cache)
        self._payload = history, first_token
        return 0

    def receive(self) -> tuple[Any, list[int], int, int]:
        if self.ref is None or self._payload is None:
            raise ValueError("handoff unavailable")
        self.ref = self.manager.handoff(self.ref, transfer_id=self.ref.cache_id)
        history, token = self._payload
        self._payload = None
        return self.manager.get(self.ref, owner="decode"), history, token, 0

    def release(self) -> None:
        if self.ref:
            self.manager.release(self.ref)
        self.ref = None
        self._payload = None
        self._released = True


@dataclass(slots=True)
class RequestState:
    request_id: str
    attempt_id: str
    tenant: str
    prompt: tuple[int, ...]
    limit: int
    ignore_eos: bool = False
    deadline: float | None = None
    on_prefill: Callable[[torch.Tensor, Any], None] | None = None
    cache: Any = None
    offset: int = 0
    history: list[int] = field(default_factory=list)
    output: list[int] = field(default_factory=list)
    slot: int | None = None
    connector: LocalConnector | None = None
    segments: SegmentedDecode | None = None
    options: dict[str, Any] = field(default_factory=dict)
    lease: Lease | None = None
    partial: PrefillSlice | None = None
    prefix_path: tuple[bytes, ...] = ()
    restored_tokens: int = 0

    @property
    def reservation(self) -> int:
        return len(self.prompt) + self.limit


@dataclass(frozen=True, slots=True)
class Event:
    request_id: str
    attempt_id: str
    token_index: int
    token_id: int | None
    finish_reason: Literal["length", "stop", "timeout"] | None


class PrefillExecutor:
    def __init__(self, model: ReferenceModel, chunk_tokens: int) -> None:
        if chunk_tokens < 1:
            raise ValueError("invalid chunk size")
        self.model = model
        self.chunk_tokens = chunk_tokens
        self.prefixes: LiteCache | None = None

    @torch.inference_mode()
    def advance(self, state: RequestState, *, layer_budget: int = 0) -> int | None:
        """Append only unseen prompt IDs. T1 remains outside the committed cache."""
        if state.offset >= len(state.prompt) or state.output:
            raise ValueError("prefill already finished")
        device = self.model.weights.device
        lm = self.model.model
        lease = state.lease
        if self.prefixes is not None and state.offset == 0 and state.partial is None:
            from .qwen4_litecache import prefix_keys

            assert lease is not None
            state.prefix_path = prefix_keys(state.tenant, state.prompt, self.prefixes.revision)
            hit = self.prefixes.restore(state.prefix_path, lease, lm.config)
            if hit is not None:
                state.cache, logits = hit
                state.restored_tokens = state.offset = lease.length
                if state.offset == len(state.prompt):
                    return self._first(state, logits)
        ids = None
        end = state.partial.end if state.partial else min(state.offset + self.chunk_tokens, len(state.prompt))
        if state.partial is None:
            ids = torch.tensor([state.prompt[state.offset:end]], dtype=torch.long, device=device)
            if lease is not None:
                from .qwen4_paged import PrefillSlice, bind_cache

                if state.cache is None:
                    state.cache = bind_cache(lease, lm.config)
                lease.grow(end)
                lease.append_rows = lease.rows(state.offset, end)
                if 0 < layer_budget < lm.config.num_hidden_layers:
                    lease.partial_start = state.offset
                    state.partial = PrefillSlice(lm.model, ids, state.cache, state.offset)
        if state.partial is None:
            assert ids is not None
            kwargs = {"qsa_unpadded": True} if self.model.qsa_decode else {}
            result = lm(input_ids=ids, cache=state.cache, use_cache=True, logits_to_keep=1, **kwargs)
            state.cache = getattr(result, "cache", None)
            if state.cache is None:
                state.cache = result.past_key_values
            logits = result.logits
        else:
            assert lease is not None
            logits = state.partial.advance(lm, layer_budget)
            if logits is not None:
                state.partial = None
                lease.partial_start = None
        if state.partial is None:
            state.offset = end
            if self.prefixes is not None and end % self.chunk_tokens == 0:
                assert lease is not None and logits is not None
                depth = end // self.chunk_tokens
                self.prefixes.publish(state.prefix_path[depth - 1], lease, state.cache, logits, lm.config,
                                      last_boundary=depth == len(state.prefix_path))
        if state.offset < len(state.prompt):
            if device.type == "cuda":
                torch.cuda.current_stream(device).synchronize()
            return None
        assert logits is not None
        return self._first(state, logits)

    @staticmethod
    def _first(state: RequestState, logits: torch.Tensor) -> int:
        if state.on_prefill:
            if state.lease is not None:
                from .qwen4_paged import logical_cache

                state.on_prefill(logits, logical_cache(state.cache))
            else:
                state.on_prefill(logits, state.cache)
        return int(logits[:, -1].argmax(dim=-1).item())


def _new_graph_slot(template: SegmentedDecode) -> SegmentedDecode:
    """Share the model, never its captured mutable state or static input buffers."""
    short = template.short
    slot = SegmentedDecode(
        template.model, template.experts, template.spans, replay=template.replay,
        short=ShortQSAWorkspace(short.layers, short.capacity) if short else None,
        fused_residuals=template.fused_residuals, sparse_capacity=template.sparse_capacity,
    )
    slot.optimize_state = template.optimize_state
    slot.fuse_mlp_residuals = template.fuse_mlp_residuals
    return slot


class DecodeExecutor:
    """Slots survive normal request completion. Failed slots are discarded."""

    # Bound physical combinations even under continuous replacement.
    GROUP_LIMIT = 24

    def __init__(self, model: ReferenceModel, *, multi_slot: bool = False,
                 reuse_graph_warmup: bool = False) -> None:
        self.model = model
        self.multi_slot = multi_slot
        self.reuse_graph_warmup = reuse_graph_warmup
        self.capture_stream: torch.cuda.Stream | None = None
        self.warmed_widths: set[int] = set()
        self.warmup_reuses = 0
        self.slots: dict[tuple[int, SegmentedDecode], SegmentedDecode] = {}
        self.batches: OrderedDict[tuple[int, ...], BatchedDecode] = OrderedDict()
        self.evictions = 0
        self.pair_steps = self.pair_captures = 0
        self.wide_steps = self.wide_rows = self.wide_captures = 0

    def discard(self, slot: int) -> None:
        self.warmed_widths.clear()
        for slots in list(self.batches):
            if slot in slots:
                del self.batches[slots]
        for key in list(self.slots):
            if key[0] == slot:
                del self.slots[key]

    @torch.inference_mode()
    def begin(self, state: RequestState, connector: StateConnector, slot: int) -> None:
        if state.slot is not None or state.output or state.limit < 2:
            raise ValueError("invalid Decode start")
        cache, history, first, _ = connector.receive()
        if tuple(history) != state.prompt or not 0 <= first < self.model.model.config.vocab_size:
            raise ValueError("handoff does not match request")
        if state.lease is not None:
            from .qwen4_paged import receive_cache

            if state.lease.slot != slot:
                raise ValueError("Decode slot does not own the lease")
            cache = receive_cache(state.lease, self.model.model.config, cache, len(history))
        state.cache, state.history, state.slot = cache, history, slot
        state.output.append(first)
        state.offset = len(history)
        model = self.model
        template = model.segments
        short = model.short_segments
        if state.lease is None and short and short.short and state.reservation <= short.short.capacity:
            template = short
        if model.sparse_segments and model.sparse_segments.supports_sparse(state.offset, state.limit):
            template = model.sparse_segments
        if template is None:
            return
        key = slot, template
        if key not in self.slots:
            self.slots[key] = _new_graph_slot(template)
        state.segments = self.slots[key]
        state.segments.begin_request(cache)
        if template.short is None and template is not model.sparse_segments:
            if model.reserve_qsa_kv and state.lease is None:
                from .qwen4_qsa import ReservedQSAKV

                state.options["qsa_decode_kv"] = ReservedQSAKV(state.reservation - 1)
            if model.optimize_qsa_index:
                from .qwen4_qsa import QSAIndexWorkspace

                state.options["qsa_index_workspace"] = QSAIndexWorkspace(state.reservation - 1)

    def _prepare(self, state: RequestState) -> int:
        if state.slot is None or len(state.output) >= state.limit:
            raise ValueError("no pending Decode input")
        token = state.output[-1]
        if state.lease is not None:
            lease = state.lease
            lease.grow(state.offset + 1)
            page, offset = divmod(state.offset, lease.pool.page_size)
            position = lease.pool.positions[lease.slot]
            position.fill_(lease.pages[page] * lease.pool.page_size + offset)
            lease.append_rows = position
        state.history.append(token)
        return token

    def can_batch(self, states: list[RequestState]) -> bool:
        if not 2 <= len(states) <= 8 or not self.model.supports_verification or not self.model.host_ple:
            return False
        cfg = self.model.model.config
        if (cfg.hidden_size, cfg.hc_count, cfg.num_experts_per_tok) != (2048, 4, 8):
            return False
        first = states[0].lease
        if first is None or len({s.slot for s in states}) != len(states):
            return False
        return all(
            s.lease is not None and s.lease.pool is first.pool and s.slot == s.lease.slot
            and s.segments is not None and s.segments.sparse_capacity and s.segments.fuse_mlp_residuals
            for s in states
        )

    @torch.inference_mode()
    def advance_joint(self, states: list[RequestState]) -> list[int]:
        # A reversed queue can reuse the original Graph. Return events in queue order.
        if not self.can_batch(states):
            raise ValueError("incompatible Decode slots")
        width = len(states)
        by_slot = {s.lease.slot: s for s in states if s.lease is not None}
        slots = tuple(sorted(by_slot))
        ordered = [by_slot[k] for k in slots]
        ids = torch.tensor([[self._prepare(s)] for s in ordered], dtype=torch.long, device=self.model.weights.device)
        batch = self.batches.get(slots)
        pair = width == 2 and not self.multi_slot
        if batch is None or not batch.matches(ordered):
            if batch is None and len(self.batches) >= self.GROUP_LIMIT:
                self.batches.popitem(last=False)
                self.evictions += 1
            if self.reuse_graph_warmup and self.multi_slot:
                if self.capture_stream is None:
                    self.capture_stream = torch.cuda.Stream(device=ids.device)
                # The model and sparse Graph template are fixed for this executor.
                # Rebuild all bindings even when the stream has seen this shape.
                warmed = width in self.warmed_widths
                batch = BatchedDecode(ordered, capture_stream=self.capture_stream, warmed=warmed)
                self.warmup_reuses += int(warmed)
            else:
                batch = BatchedDecode(ordered)
            self.batches[slots] = batch
            if pair:
                self.pair_captures += 1
            else:
                self.wide_captures += 1
        self.batches.move_to_end(slots)
        logits = batch.step(ordered, ids)
        values = logits[:, -1].argmax(dim=-1).tolist()
        if self.capture_stream is not None:
            self.warmed_widths.add(width)
        if pair:
            self.pair_steps += 1
        else:
            self.wide_steps += 1
            self.wide_rows += width
        for state, value in zip(ordered, values, strict=True):
            state.offset += 1
            state.output.append(value)
        return [state.output[-1] for state in states]

    @torch.inference_mode()
    def advance(self, state: RequestState) -> int:
        token = self._prepare(state)
        ids = torch.tensor([[token]], dtype=torch.long, device=self.model.weights.device)
        if state.segments is not None:
            logits = state.segments.step(
                ids, state.cache, state.offset, qsa_unpadded=self.model.qsa_decode is not None,
                ple_history=state.history if self.model.host_ple else None, **state.options,
            )
        else:
            kwargs = {"qsa_unpadded": True} if self.model.qsa_decode else {}
            result = self.model.model(input_ids=ids, cache=state.cache, use_cache=True, logits_to_keep=1, **kwargs)
            state.cache = getattr(result, "cache", None)
            if state.cache is None:
                state.cache = result.past_key_values
            logits = result.logits
        state.offset += 1
        value = int(logits[:, -1].argmax(dim=-1).item())
        state.output.append(value)
        return value


class Qwen4Runtime:
    """Drive on one stream. Optional FIFO overflow holds only host request metadata."""

    def __init__(
        self, model: ReferenceModel, *, context_tokens: int, max_active: int = 2,
        token_budget: int | None = None, chunk_tokens: int = 2048, decode_burst: int = 2,
        paged: bool | None = None, page_size: int = 16, memory_budget_bytes: int | None = None,
        workspace_bytes_per_slot: int = 512 << 20, max_waiting: int = 0,
        prefill_slice_layers: int = 0, slice_round: bool = False, wide_decode: bool = False,
        adaptive_decode: bool = False, chunk_round: bool = False, stable_slots: bool = False,
        reuse_graph_warmup: bool = False, litecache_bytes: int = 0, litecache_revision: str = "",
        litecache_shared_pages: bool = False,
        litecache_checkpoint_tokens: int = 2048, litecache_policy: Literal["lru", "slru"] = "lru",
    ) -> None:
        if not 1 <= context_tokens <= model.model.config.max_position_embeddings or min(max_active, decode_burst) < 1:
            raise ValueError("invalid runtime limits")
        self.model = model
        self.context_tokens = context_tokens
        self.budget = token_budget if token_budget is not None else context_tokens * max_active
        if self.budget < 1 or max_waiting < 0:
            raise ValueError("invalid token budget")
        self.prefill = PrefillExecutor(model, chunk_tokens)
        if type(prefill_slice_layers) is not int or prefill_slice_layers < 0:
            raise ValueError("invalid Prefill layer budget")
        self.prefill_slice_layers = prefill_slice_layers
        self.slice_round = slice_round
        self.wide_decode = wide_decode or adaptive_decode
        self.adaptive_decode = adaptive_decode
        self.chunk_round = chunk_round
        self.stable_slots = stable_slots
        self._pending_round: set[str] = set()
        self._yields = 0
        self.decode = DecodeExecutor(model, multi_slot=max_active > 2, reuse_graph_warmup=reuse_graph_warmup)
        self._owner = get_ident()
        device = model.weights.device
        if paged is None:
            paged = bool(model.qsa_decode and device.type == "cuda" and model.weights.dtype == torch.bfloat16)
        if litecache_shared_pages and not litecache_bytes:
            raise ValueError("shared pages require LiteCache")
        if not litecache_bytes and (litecache_checkpoint_tokens != 2048 or litecache_policy != "lru"):
            raise ValueError("checkpoint and eviction options require LiteCache")
        if litecache_bytes:
            from .qwen4_litecache import CHUNK, LiteCache

            if not paged or chunk_tokens != CHUNK:
                raise ValueError("LiteCache requires paging and 2048-token chunks")
        self.memory: Qwen4Memory | None = None
        self._rejections = 0
        if paged:
            if not model.qsa_decode or model.weights.dtype != torch.bfloat16:
                raise ValueError("paged Qwen4 requires indexed BF16 QSA")
            # A loaded model may have a larger captured index capacity than this service.
            graph_capacity = model.sparse_segments.sparse_capacity if model.sparse_segments else 0
            layout = Layout.from_config(model.model.config, max(context_tokens, graph_capacity))
            self.memory = Qwen4Memory(
                layout, device, context_tokens, max_active, self.budget, page_size=page_size,
                budget_bytes=memory_budget_bytes, workspace_bytes=workspace_bytes_per_slot,
            )
        elif memory_budget_bytes is not None:
            raise ValueError("memory budget requires paging")
        if litecache_bytes:
            self.prefill.prefixes = LiteCache(
                litecache_bytes, litecache_revision, pool=self.memory if litecache_shared_pages else None,
                checkpoint_tokens=litecache_checkpoint_tokens, policy=litecache_policy,
            )
        self._stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
        self._running = False
        self._manager = CacheManager("qwen4")
        self._requests: dict[str, RequestState] = {}
        self._waiting: dict[str, RequestState] = {}
        self._max_waiting = max_waiting
        self._free = list(reversed(range(max_active)))
        self._max_active = max_active
        self._prefill: deque[str] = deque()
        self._decode: deque[str] = deque()
        self._burst = 0
        self._max_burst = decode_burst
        self._reserved = self._handoffs = self._chunks = self._steps = 0
        self._last_attempt: str | None = None
        self._switches = self._switch_dispatch_ns = 0

    def _check(self) -> None:
        if self._running or get_ident() != self._owner:
            raise RuntimeError("Qwen4Runtime requires a single non-reentrant owner")
        if self._stream is not None and self._stream != torch.cuda.current_stream(self.model.weights.device):
            raise RuntimeError("Qwen4Runtime must stay on its original stream")

    def submit(
        self, request_id: str, tokens: list[int], limit: int, *, tenant: str,
        ignore_eos: bool = False, timeout_s: float | None = None,
        on_prefill: Callable[[torch.Tensor, Any], None] | None = None,
    ) -> str:
        self._check()
        if not request_id or not tenant or request_id in self._requests or request_id in self._waiting:
            raise ValueError("missing tenant or invalid live request ID")
        if timeout_s is not None and (not isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("invalid timeout")
        vocab = self.model.model.config.vocab_size
        if (not tokens or type(limit) is not int or limit < 1 or len(tokens) + limit > self.context_tokens
                or any(type(t) is not int or not 0 <= t < vocab for t in tokens)):
            raise ValueError("invalid prompt IDs or context/output budget")
        deadline = monotonic() + timeout_s if timeout_s is not None else None
        state = RequestState(request_id, uuid4().hex, tenant, tuple(tokens), limit, ignore_eos, deadline, on_prefill)
        if self._waiting or not self._fits(state):
            possible = state.reservation <= self.budget and (
                self.memory is None or self.memory.blocks(state.reservation) <= self.memory.capacity
            )
            if possible and len(self._waiting) < self._max_waiting:
                self._waiting[request_id] = state
                return state.attempt_id
            self._rejections += 1
            if self.memory and self.memory.blocks(state.reservation) > self.memory.capacity - self.memory.reserved:
                self.memory.failures += 1
            raise CapacityError("request slots, page budget or waiting queue exhausted")
        self._activate(state)
        return state.attempt_id

    def _fits(self, state: RequestState) -> bool:
        return (len(self._requests) < self._max_active and self._reserved + state.reservation <= self.budget
                and (self.memory is None or self.memory.blocks(state.reservation)
                     <= self.memory.capacity - self.memory.reserved))

    def _activate(self, state: RequestState) -> None:
        if self.memory is not None:
            # Repeated bursts should bind the same cohorts to the same Graphs.
            # Never reorder an occupied slot or alter the page free list.
            if self.stable_slots and not self._requests:
                self.memory.slots.sort(reverse=True)
            state.lease = self.memory.reserve(state.reservation)
            prefixes = self.prefill.prefixes
            if prefixes is not None and prefixes.pool is not None:
                state.lease.reclaim = prefixes.evict_one
        self._requests[state.request_id] = state
        self._reserved += state.reservation
        self._prefill.append(state.request_id)

    def _refill(self) -> None:
        while self._waiting:
            state = next(iter(self._waiting.values()))
            if not self._fits(state):
                break
            self._activate(state)
            del self._waiting[state.request_id]

    def clear_litecache(self) -> None:
        """Invalidate runtime-local snapshots. Restored requests already own their state."""
        self._check()
        if self.prefill.prefixes is not None:
            self.prefill.prefixes.clear()

    def stats(self) -> dict[str, int]:
        return dict(active=len(self._requests), waiting=len(self._waiting),
                    reserved_tokens=self._reserved, active_handles=self._manager.active_count,
                    occupied_slots=len(self.memory.active) if self.memory else self._max_active - len(self._free),
                    retained_graphs=len(self.decode.slots), admission_rejections=self._rejections,
                    paired_steps=self.decode.pair_steps, paired_captures=self.decode.pair_captures,
                    retained_pair_graphs=sum(len(b.graphs) for b in self.decode.batches.values())
                    if self._max_active == 2 else 0,
                    wide_steps=self.decode.wide_steps, wide_rows=self.decode.wide_rows,
                    wide_captures=self.decode.wide_captures,
                    retained_wide_graphs=sum(len(b.graphs) for b in self.decode.batches.values())
                    if self._max_active > 2 else 0,
                    joint_groups=len(self.decode.batches), joint_evictions=self.decode.evictions,
                    joint_warmup_reuses=self.decode.warmup_reuses,
                    **(self.memory.stats() if self.memory else {}),
                    **(self.prefill.prefixes.stats() if self.prefill.prefixes else {}),
                    handoffs=self._handoffs, prefill_chunks=self._chunks, prefill_yields=self._yields,
                    decode_steps=self._steps,
                    switches=self._switches, switch_dispatch_ns=self._switch_dispatch_ns)

    def _finish(self, state: RequestState, *, failed: bool = False) -> None:
        self._pending_round.discard(state.attempt_id)
        if state.partial is not None:
            # Different layers now have different lengths. Never recycle this binding.
            failed = True
            state.partial = None
        if state.connector:
            state.connector.release()
        if state.slot is not None and state.lease is None:
            if failed:
                self.decode.discard(state.slot)
            self._free.append(state.slot)
        if state.lease is not None:
            state.lease.release(failed=failed)
            if failed:
                self.decode.discard(state.lease.slot)
        del self._requests[state.request_id]
        self._reserved -= state.reservation
        if not self._requests:
            self._last_attempt = None
        self._refill()

    def cancel(self, request_id: str, attempt_id: str) -> bool:
        self._check()
        if request_id in self._waiting and self._waiting[request_id].attempt_id == attempt_id:
            del self._waiting[request_id]
            self._refill()
            return True
        state = self._requests.get(request_id)
        if not state or state.attempt_id != attempt_id:
            return False
        (self._decode if state.slot is not None else self._prefill).remove(request_id)
        self._finish(state)
        return True

    @property
    def next_request(self) -> str | None:
        for state in self._waiting.values():
            if state.deadline is not None and monotonic() >= state.deadline:
                return state.request_id
        if self._decode and (not self._prefill or self._burst < self._max_burst or self._pending_round):
            return self._decode[0]
        return self._prefill[0] if self._prefill else None

    def pair_ready(self) -> bool:
        return self._max_active == 2 and self.joint_width() == 2

    def joint_width(self) -> int:
        """Keep FIFO order and never take a row twice in the same slice round."""
        width = len(self._decode)
        if width < 2 or self.next_request != self._decode[0]:
            return 0
        if self._max_active != 2:
            if not self.wide_decode or self._max_active not in (4, 8):
                return 0
            if self.adaptive_decode:
                if self._prefill and not self._pending_round:
                    return 0
                # Only consume the contiguous eligible FIFO prefix. A short
                # stream, expired head or already served attempt ends the group.
                prefix: list[RequestState] = []
                for key in self._decode:
                    state = self._requests[key]
                    if ((self._pending_round and state.attempt_id not in self._pending_round)
                            or (state.deadline is not None and monotonic() >= state.deadline)):
                        break
                    prefix.append(state)
                    if len(prefix) >= 2 and not self.decode.can_batch(prefix):
                        prefix.pop()
                        break
                return len(prefix) if len(prefix) >= 2 else 0
            if width < self._max_active-1:
                return 0
            # Ordinary chunk boundaries keep their scalar burst. A slice round
            # can serve all pending rows at once, without crossing its boundary.
            if self._prefill and len(self._pending_round) != width:
                return 0
        states = [self._requests[key] for key in self._decode]
        if self._pending_round and any(s.attempt_id not in self._pending_round for s in states):
            return 0
        if self.decode.can_batch(states) and all(
            s.deadline is None or monotonic() < s.deadline for s in states
        ):
            return width
        return 0

    def advance_batch(self) -> tuple[Event, ...]:
        """One Prefill turn, singleton or joint Decode. Partial chunks emit no events."""
        self._check()
        if width := self.joint_width():
            states = [self._requests[self._decode.popleft()] for _ in range(width)]
            self._running = True
            indices = [len(s.output) for s in states]
            self._pending_round.difference_update(s.attempt_id for s in states)
            self._burst += 1 if self._max_active == 2 else width
            self._last_attempt = None
            try:
                values = self.decode.advance_joint(states)
                self._steps += len(states)
                events = []
                for state, index, token in zip(states, indices, values, strict=True):
                    event = self._emit(state, index, token, True)
                    assert event is not None
                    events.append(event)
                return tuple(events)
            except BaseException:
                # No mutated row can safely resume after partial execution.
                for state in states:
                    if state.request_id in self._requests:
                        if state.request_id in self._decode:
                            self._decode.remove(state.request_id)
                        self._finish(state, failed=True)
                raise
            finally:
                self._running = False
        event = self.advance()
        return (event,) if event else ()

    def advance(self) -> Event | None:
        self._check()
        start = perf_counter_ns()
        request_id = self.next_request
        if request_id is None:
            return None
        if request_id in self._waiting:
            expired = self._waiting.pop(request_id)
            self._refill()
            return Event(request_id, expired.attempt_id, 0, None, "timeout")
        state = self._requests[request_id]
        decoding = state.slot is not None
        self._pending_round.discard(state.attempt_id)
        (self._decode if decoding else self._prefill).popleft()
        self._burst = self._burst + 1 if decoding else 0
        # Host selection only. Each live request keeps its slot across turns.
        if self._last_attempt is not None and self._last_attempt != state.attempt_id:
            self._switches += 1
            self._switch_dispatch_ns += perf_counter_ns() - start
        self._last_attempt = state.attempt_id
        self._running = True
        try:
            return self._execute(state, decoding)
        except BaseException:
            self._finish(state, failed=True)
            raise
        finally:
            self._running = False

    def _execute(self, state: RequestState, decoding: bool) -> Event | None:
        index = len(state.output)
        token: int | None = None
        if state.deadline is None or monotonic() < state.deadline:
            if decoding:
                token = self.decode.advance(state)
                self._steps += 1
            else:
                budget = self.prefill_slice_layers if self._decode and state.lease is not None else 0
                token = self.prefill.advance(state, layer_budget=budget)
                if state.partial is None:
                    self._chunks += int(state.restored_tokens != len(state.prompt))
                else:
                    self._yields += 1
                    # Snapshot attempts, not slot numbers. Never extend a turn on refill.
                    if self.slice_round:
                        self._pending_round = {self._requests[k].attempt_id for k in self._decode}
                        self._burst = self._max_burst
                    else:
                        self._burst = self._max_burst - 1
        event = self._emit(state, index, token, decoding)
        if (not decoding and self.chunk_round and self.slice_round and self.prefill_slice_layers
                and self.memory is not None and state.partial is None and self._decode):
            # Snapshot even at an empty Prefill queue. A partial Decode batch
            # can release a slot and admit the next Prefill before its suffix runs.
            self._pending_round = {self._requests[k].attempt_id for k in self._decode}
            self._burst = self._max_burst
        return event

    def _emit(self, state: RequestState, index: int, token: int | None, decoding: bool) -> Event | None:
        reason: Literal["length", "stop", "timeout"] | None = None
        if state.deadline is not None and monotonic() >= state.deadline:
            reason, token = "timeout", None
        elif token is None:
            if state.partial is not None:
                self._prefill.appendleft(state.request_id)
            else:
                self._prefill.append(state.request_id)
            return None
        elif not state.ignore_eos and token in self.model.eos:
            reason = "stop"
        elif index + 1 == state.limit:
            reason = "length"
        if reason:
            self._finish(state)
        else:
            if not decoding:
                assert token is not None
                state.connector = LocalConnector(self._manager, state.request_id, state.attempt_id)
                state.connector.publish(state.cache, list(state.prompt), token)
                slot = state.lease.slot if state.lease is not None else self._free[-1]
                # begin() can fail before acquiring the slot (e.g. invalid handoff).
                try:
                    self.decode.begin(state, state.connector, slot)
                finally:
                    if state.slot is not None and state.lease is None:
                        self._free.pop()
                self._handoffs += 1
            self._decode.append(state.request_id)
        return Event(state.request_id, state.attempt_id, index, token, reason)
