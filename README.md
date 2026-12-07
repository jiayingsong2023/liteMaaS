# mini-pd-engine

V0.0.1 runs one chat request on a single device through a local Prefill and Decode loop. The model is Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`. The default backend uses BF16 on ROCm. The explicit CPU mode uses FP32.

## Run on Linux x86-64

Install Python 3.12 and ROCm on a supported AMD device, then run from this repository.

```bash
uv sync
uv run mini-pd-engine --prompt "Hello" --max-new-tokens 16
```

The CLI downloads the pinned model on first use if needed. Pass `--model-dir /path/to/Qwen2.5-0.5B-Instruct` or set `MINI_PD_MODEL_DIR` to use a local copy. The loader checks the weights, tokenizer, and configuration against the pinned SHA-256 digests. The CLI accepts up to 128 output tokens and a total context budget of 4,096 tokens after chat templating.

## Verify

```bash
uv run pytest -q
uv run python tests/verify_reference.py --device rocm --output /tmp/mini-pd-rocm.json
```

The unit tests use a seeded model with small random weights. The reference script compares the pinned pretrained model against Hugging Face on each generated token and records the raw logits errors and the reference configuration.

[Design v1.2](docs/design.md)
[M0 and M1 verification](docs/verification.md)
