import argparse
import asyncio
import os
import signal
import sys
from contextlib import aclosing

import grpc
import torch
from transformers import Qwen2ForCausalLM

from ..model import MODEL_REVISION, encode_prompt, load_model, load_tokenizer
from .controller import Controller
from .service import serve


async def _serve(args: argparse.Namespace) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    def loader() -> tuple[Qwen2ForCausalLM, tuple[int, ...]]:
        model, _ = load_model(args.model_dir, args.device)
        return model, tuple(model.generation_config.eos_token_id)

    async with serve(args.listen, loader, model_revision=MODEL_REVISION) as endpoint:
        print(endpoint.address, flush=True)
        await stop.wait()


async def _generate(args: argparse.Namespace) -> None:
    tokenizer = await asyncio.to_thread(load_tokenizer, args.model_dir)
    prompt_ids = encode_prompt(tokenizer, args.prompt, torch.device("cpu"))[0].tolist()
    tokens = []
    async with Controller(args.endpoint) as controller:
        if controller.descriptor is None or controller.descriptor.model_revision != MODEL_REVISION:
            raise RuntimeError("executor model revision does not match the controller tokenizer")
        async with aclosing(
            controller.generate(prompt_ids, max_new_tokens=args.max_new_tokens, timeout=args.timeout)
        ) as events:
            async for event in events:
                tokens.append(event.token_id)
    print(tokenizer.decode(tokens, skip_special_tokens=True))


def main() -> int:
    parser = argparse.ArgumentParser(description="M3 gRPC executor and controller")
    parser.add_argument("--model-dir", default=os.environ.get("MINI_PD_MODEL_DIR"))
    commands = parser.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve")
    server.add_argument("--listen", default="127.0.0.1:50051")
    server.add_argument("--device", choices=("rocm", "cpu"), default="rocm")
    client = commands.add_parser("generate")
    client.add_argument("--endpoint", default="127.0.0.1:50051")
    client.add_argument("--prompt", required=True)
    client.add_argument("--max-new-tokens", type=int, default=16)
    client.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    try:
        asyncio.run(_serve(args) if args.command == "serve" else _generate(args))
    except (ValueError, OSError, RuntimeError, TimeoutError, grpc.RpcError) as error:
        print(f"mini-pd-remote: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
