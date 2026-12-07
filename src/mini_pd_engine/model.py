from hashlib import file_digest
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, PreTrainedTokenizerBase, Qwen2ForCausalLM

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_FILES = {
    "config.json": "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45",
    "generation_config.json": "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6",
    "merges.txt": "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3",
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583",
    "vocab.json": "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
}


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

    source = _verified_snapshot(model_dir, tuple(MODEL_FILES))
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = Qwen2ForCausalLM.from_pretrained(
        source, local_files_only=True, use_safetensors=True, dtype=dtype
    )
    return model.to(target).eval(), tokenizer


def _verified_snapshot(model_dir: str | None, filenames: tuple[str, ...]) -> Path:
    if model_dir is None:
        model_dir = snapshot_download(
            MODEL_ID, revision=MODEL_REVISION, allow_patterns=list(filenames)
        )
    source = Path(model_dir)
    for filename in filenames:
        expected = MODEL_FILES[filename]
        with (source / filename).open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"{filename} does not match pinned revision {MODEL_REVISION}")

    return source


def load_tokenizer(model_dir: str | None) -> PreTrainedTokenizerBase:
    files = tuple(name for name in MODEL_FILES if name not in {"model.safetensors", "generation_config.json"})
    return AutoTokenizer.from_pretrained(_verified_snapshot(model_dir, files), local_files_only=True)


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
