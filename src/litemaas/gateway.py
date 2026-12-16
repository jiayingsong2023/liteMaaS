"""OpenAI-compatible HTTP gateway for shared or split executors."""

import argparse
import asyncio
import json
import logging
import os
from collections.abc import AsyncIterator
from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass, field
from time import time
from typing import Literal
from uuid import uuid4

import grpc
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from transformers import PreTrainedTokenizerBase

from .tokenizer import MODEL_ID, MODEL_REVISION, load_tokenizer
from . import CapacityError
from .remote import VERSION
from .remote.controller import Controller
from .remote.distributed import DeviceBudget, DistributedController
from .remote.runtime_pb2 import DescribeRequest, Descriptor, TokenEvent


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=32768)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model: str
    messages: list[Message] = Field(min_length=1, max_length=32)
    stream: bool = False
    max_tokens: int | None = Field(default=None, ge=1, le=128)
    max_completion_tokens: int | None = Field(default=None, ge=1, le=128)
    temperature: Literal[0] | None = None
    n: Literal[1] = 1


@dataclass
class TextOutput:
    tokenizer: PreTrainedTokenizerBase
    tokens: list[int] = field(default_factory=list)
    text: str = ""

    def add(self, event: TokenEvent) -> str:
        self.tokens.append(event.token_id)
        decoded = self.tokenizer.decode(
            self.tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        # Byte-level tokenizers may emit a replacement character until the next token completes UTF-8.
        if not event.finish_reason:
            decoded = decoded.rstrip("\ufffd")
        if not decoded.startswith(self.text):
            raise RuntimeError("tokenizer changed text already published")
        delta = decoded[len(self.text):]
        self.text = decoded
        return delta


def frame(value: object) -> str:
    return f"data: {json.dumps(value, ensure_ascii=False)}\n\n"


def rpc_http_error(error: grpc.aio.AioRpcError) -> HTTPException:
    status = {
        grpc.StatusCode.INVALID_ARGUMENT: 400,
        grpc.StatusCode.RESOURCE_EXHAUSTED: 429,
        grpc.StatusCode.DEADLINE_EXCEEDED: 504,
        grpc.StatusCode.UNAVAILABLE: 503,
        grpc.StatusCode.FAILED_PRECONDITION: 503,
    }.get(error.code(), 502)
    if status >= 500:
        logging.getLogger(__name__).warning("Executor RPC failed (%s): %s", error.code().name, error.details())
    return HTTPException(status, error.details() if status in {400, 429} else "executor call failed")


def create_app(
    model_dir: str | None, executor: str, *, distributed: DistributedController | None = None,
    request_timeout: float = 30,
) -> FastAPI:
    if not 0 < request_timeout <= 300:
        raise ValueError("request timeout must be in (0, 300]")
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.tokenizer = await asyncio.to_thread(load_tokenizer, model_dir)
        runtime = distributed if distributed is not None else Controller(executor, require_ready=False)
        async with runtime as controller:
            app.state.controller = controller
            yield

    app = FastAPI(lifespan=lifespan)

    def available() -> bool:
        if distributed is not None:
            return all(endpoint.descriptor is not None for endpoint in (distributed.prefill, distributed.decode))
        descriptor = app.state.controller.descriptor
        return (
            descriptor is not None and descriptor.model_revision == MODEL_REVISION
            and descriptor.role == "hybrid"
        )

    @app.get("/healthz")
    async def health() -> dict[str, str]:
        return {"status": "alive"}

    @app.get("/readyz")
    async def ready() -> dict[str, str]:
        if not available():
            raise HTTPException(503, "executor is unavailable")
        if distributed is not None:
            try:
                await distributed.describe()
            except (RuntimeError, ValueError, grpc.aio.AioRpcError) as error:
                raise HTTPException(503, "executor pair is unavailable") from error
        return {"status": "ready"}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics() -> PlainTextResponse:
        if not available():
            raise HTTPException(503, "executor is unavailable")
        try:
            if distributed is not None:
                descriptors = await distributed.describe()
            else:
                descriptors = (await app.state.controller.stub.Describe(
                    DescribeRequest(protocol_version=VERSION), timeout=1,
                ),)
        except grpc.aio.AioRpcError as error:
            raise rpc_http_error(error) from error
        except (RuntimeError, ValueError) as error:
            raise HTTPException(503, "executor pair is unavailable") from error
        return PlainTextResponse(
            "".join(render_metrics(stats, distributed is not None) for stats in descriptors),
            media_type="text/plain; version=0.0.4",
        )

    def render_metrics(stats: Descriptor, split: bool) -> str:
        values = {
            "active_requests": stats.active_requests,
            "active_caches": stats.active_caches,
            "reserved_kv_bytes": stats.reserved_kv_bytes,
            "prefill_steps_total": stats.prefill_steps,
            "prefill_chunks_total": stats.prefill_chunks,
            "prefill_chunk_limit": stats.prefill_chunk_limit,
            "decode_burst_limit": stats.decode_burst_limit,
            "kv_block_size": stats.kv_block_size,
            "free_kv_blocks": stats.free_kv_blocks,
            "paged_decode_enabled": int(stats.paged_decode_enabled),
            "paged_decode_steps_total": stats.paged_decode_steps,
            "decode_steps_total": stats.decode_steps,
            "handoffs_total": stats.handoffs,
            "network_kv_bytes_total": stats.network_kv_bytes,
        }
        label = f'{{role="{stats.role}"}}' if split else ""
        if split:
            values.update(active_ipc_slabs=stats.active_ipc_slabs, ipc_slab_bytes=stats.ipc_slab_bytes,
                          ipc_imports_total=stats.ipc_imports)
        return "".join(f"litemaas_{name}{label} {value}\n" for name, value in values.items())

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(body: ChatRequest) -> StreamingResponse | dict[str, object]:
        if body.model != MODEL_ID:
            raise HTTPException(404, "unknown model")
        if not available():
            raise HTTPException(503, "executor is unavailable")
        if body.max_tokens is not None and body.max_completion_tokens is not None:
            raise HTTPException(400, "specify only one token limit")
        limit = body.max_completion_tokens or body.max_tokens or 16
        tokenizer = app.state.tokenizer
        try:
            ids = await asyncio.to_thread(
                tokenizer.apply_chat_template,
                [message.model_dump() for message in body.messages],
                tokenize=True, add_generation_prompt=True, return_dict=False,
            )
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        if not ids or len(ids) + limit > 4096:
            raise HTTPException(400, "prompt plus output limit exceeds the model context budget")
        events = app.state.controller.generate(ids, max_new_tokens=limit, timeout=request_timeout)
        try:
            first = await anext(events)
        except grpc.aio.AioRpcError as error:
            raise rpc_http_error(error) from error
        except CapacityError as error:
            raise HTTPException(429, str(error)) from error
        except (RuntimeError, TimeoutError, ValueError) as error:
            raise HTTPException(503, "executor is unavailable") from error

        base = {"id": f"chatcmpl-{uuid4().hex}", "created": int(time()), "model": MODEL_ID}
        output = TextOutput(tokenizer)

        if body.stream:
            def chunk(delta: dict[str, str], reason: str | None = None) -> str:
                return frame({
                    **base, "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
                })

            async def stream() -> AsyncIterator[str]:
                async with aclosing(events):
                    try:
                        yield chunk({"role": "assistant"})
                        event = first
                        while True:
                            text = output.add(event)
                            if text:
                                yield chunk({"content": text})
                            if event.finish_reason:
                                yield chunk({}, event.finish_reason)
                                yield "data: [DONE]\n\n"
                                return
                            event = await anext(events)
                    except (grpc.aio.AioRpcError, RuntimeError, TimeoutError, StopAsyncIteration):
                        yield frame({"error": {"message": "executor stream interrupted", "type": "server_error"}})

            return StreamingResponse(
                stream(), media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )

        async with aclosing(events):
            try:
                event = first
                output.add(event)
                while not event.finish_reason:
                    event = await anext(events)
                    output.add(event)
            except grpc.aio.AioRpcError as error:
                raise rpc_http_error(error) from error
            except (RuntimeError, StopAsyncIteration, TimeoutError) as error:
                raise HTTPException(502, "executor stream interrupted") from error
        return {
            **base, "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": output.text},
                         "finish_reason": event.finish_reason}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(output.tokens),
                      "total_tokens": len(ids) + len(output.tokens)},
        }

    return app


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default=os.environ.get("LITEMAAS_MODEL_DIR"))
    parser.add_argument("--executor", default="127.0.0.1:50051")
    parser.add_argument("--prefill")
    parser.add_argument("--decode")
    for name in ("total", "fixed", "prefill-kv", "decode-kv", "staging"):
        parser.add_argument(f"--{name}-mib", type=int)
    parser.add_argument("--listen", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--request-timeout", type=float, default=30)
    args = parser.parse_args()
    runtime = None
    if args.prefill or args.decode:
        quotas = (args.total_mib, args.fixed_mib, args.prefill_kv_mib, args.decode_kv_mib, args.staging_mib)
        if not args.prefill or not args.decode or any(quota is None for quota in quotas):
            parser.error("split mode requires both Executors and all MiB budgets")
        runtime = DistributedController(
            args.prefill, args.decode, budget=DeviceBudget(*(quota * 1024**2 for quota in quotas)),
            model_revision=MODEL_REVISION,
        )
    if not 0 < args.request_timeout <= 300:
        parser.error("request timeout must be in (0, 300]")
    app = create_app(args.model_dir, args.executor, distributed=runtime, request_timeout=args.request_timeout)
    uvicorn.run(app, host=args.listen, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
