import torch
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen2ForCausalLM

from .tokenizer import MODEL_FILES, MODEL_ID, MODEL_REVISION, load_tokenizer, verified_snapshot


def load_model(
    model_dir: str | None,
    device: str,
) -> tuple[Qwen2ForCausalLM, PreTrainedTokenizerBase]:
    if device == "rocm":
        if not torch.version.hip or not torch.cuda.is_available():
            raise RuntimeError("ROCm requires a HIP-enabled PyTorch build and a visible GPU")
        target = torch.device("cuda:0")
        dtype = torch.bfloat16
    elif device == "cpu":
        target = torch.device("cpu")
        dtype = torch.float32
    else:
        raise ValueError(f"unsupported device: {device}")

    source = verified_snapshot(model_dir, tuple(MODEL_FILES))
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = Qwen2ForCausalLM.from_pretrained(
        source, local_files_only=True, use_safetensors=True, dtype=dtype
    )
    return model.to(target).eval(), tokenizer


def encode_prompt(
    tokenizer: PreTrainedTokenizerBase, prompt: str, device: torch.device
) -> torch.Tensor:
    if not prompt.strip():
        raise ValueError("prompt must contain text")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(device)
