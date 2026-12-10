import argparse
import os
import sys

from .executor import SharedExecutor
from .model import encode_prompt, load_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Run single-request Qwen2.5 inference")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", choices=("rocm", "cpu"), default="rocm")
    parser.add_argument("--model-dir", default=os.environ.get("MINI_PD_MODEL_DIR"))
    parser.add_argument("--prefill-chunk-tokens", type=int)
    parser.add_argument("--token-budget", type=int)
    parser.add_argument("--kv-block-size", type=int)
    parser.add_argument("--paged-decode", action="store_true")
    args = parser.parse_args()
    if not args.prompt.strip() or not 1 <= args.max_new_tokens <= 128:
        parser.error("provide a non-empty prompt and a token limit in [1, 128]")

    try:
        model, tokenizer = load_model(args.model_dir, args.device)
        ids = encode_prompt(tokenizer, args.prompt, model.device)
        executor = SharedExecutor(
            model, prefill_chunk_tokens=args.prefill_chunk_tokens, token_budget=args.token_budget,
            kv_block_size=args.kv_block_size, paged_decode=args.paged_decode,
        )
        executor.submit(
            ids, max_new_tokens=args.max_new_tokens,
            eos_token_ids=model.generation_config.eos_token_id,
        )
        tokens: list[int] = []
        while (event := executor.step()) is not None:
            tokens.append(event.token_id)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"mini-pd-engine: {error}", file=sys.stderr)
        return 1
    print(tokenizer.decode(tokens, skip_special_tokens=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
