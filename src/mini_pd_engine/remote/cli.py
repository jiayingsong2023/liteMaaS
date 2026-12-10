import argparse
import asyncio
import os
import signal
import sys
from contextlib import aclosing

import grpc
import torch
from transformers import Qwen2ForCausalLM

from ..engine import generate
from ..model import MODEL_REVISION, encode_prompt, load_model, load_tokenizer
from .controller import Controller
from .distributed import DeviceBudget, DistributedController
from .service import serve


async def _serve(args: argparse.Namespace) -> None:
    if args.device == "rocm":
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("ROCm requires a HIP-enabled PyTorch build and a visible GPU")
        # Match direct inference's HIP initialization before starting the model worker.
        torch.cuda.init()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)

    def loader() -> tuple[Qwen2ForCausalLM, tuple[int, ...]]:
        model, tokenizer = load_model(args.model_dir, args.device)
        eos = tuple(model.generation_config.eos_token_id)
        if args.allow_pod_ingress:
            prompt = encode_prompt(tokenizer, "Hello", model.device)
            generate(model, prompt, max_new_tokens=1, eos_token_ids=eos)
        return model, eos

    async with serve(
        args.listen, loader, model_revision=MODEL_REVISION, role=args.role,
        executor_id=args.executor_id or args.role, data_address=args.data_listen,
        cache_budget_bytes=None if args.kv_mib is None else args.kv_mib * 1024**2,
        staging_limit_bytes=args.staging_mib * 1024**2, allow_pod_ingress=args.allow_pod_ingress,
        prefill_chunk_tokens=args.prefill_chunk_tokens, token_budget=args.token_budget,
        kv_block_size=args.kv_block_size, paged_decode=args.paged_decode,
    ) as endpoint:
        print(endpoint.address, flush=True)
        await stop.wait()


async def _generate(args: argparse.Namespace) -> None:
    tokenizer = await asyncio.to_thread(load_tokenizer, args.model_dir)
    prompt_ids = encode_prompt(tokenizer, args.prompt, torch.device("cpu"))[0].tolist()
    tokens = []
    if args.command == "distribute":
        budget = DeviceBudget(*(value * 1024**2 for value in (
            args.total_mib, args.fixed_mib, args.prefill_kv_mib, args.decode_kv_mib, args.staging_mib,
        )))
        runtime = DistributedController(args.prefill, args.decode, budget=budget, model_revision=MODEL_REVISION)
    else:
        runtime = Controller(args.endpoint)
    async with runtime as controller:
        if isinstance(controller, Controller) and (
            controller.descriptor is None or controller.descriptor.model_revision != MODEL_REVISION
        ):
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
    server.add_argument("--allow-pod-ingress", action="store_true")
    server.add_argument("--device", choices=("rocm", "cpu"), default="rocm")
    client = commands.add_parser("generate")
    server.add_argument("--role", choices=("hybrid", "prefill", "decode"), default="hybrid")
    server.add_argument("--executor-id")
    server.add_argument("--data-listen", default="127.0.0.1:0")
    server.add_argument("--kv-mib", type=int)
    server.add_argument("--staging-mib", type=int, default=64)
    server.add_argument("--prefill-chunk-tokens", type=int)
    server.add_argument("--token-budget", type=int)
    server.add_argument("--kv-block-size", type=int)
    server.add_argument("--paged-decode", action="store_true")
    client.add_argument("--endpoint", default="127.0.0.1:50051")
    distributed = commands.add_parser("distribute")
    distributed.add_argument("--prefill", required=True)
    distributed.add_argument("--decode", required=True)
    for budget in ("total", "fixed", "prefill-kv", "decode-kv", "staging"):
        distributed.add_argument(f"--{budget}-mib", type=int, required=True)
    for command in (client, distributed):
        command.add_argument("--prompt", required=True)
        command.add_argument("--max-new-tokens", type=int, default=16)
        command.add_argument("--timeout", type=float, default=30)
    args = parser.parse_args()
    try:
        asyncio.run(_serve(args) if args.command == "serve" else _generate(args))
    except (ValueError, OSError, RuntimeError, TimeoutError, grpc.RpcError) as error:
        print(f"mini-pd-remote: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
