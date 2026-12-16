"""Share the pinned Qwen2 BF16 parameters through a supervised local HIP allocation."""

from dataclasses import dataclass
import fcntl
import hashlib
import json
from math import prod
import os
from pathlib import Path

from safetensors import safe_open
import torch
from torch import nn
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from .hip_ipc import HipIpcSlab, MAX_SLAB_BYTES
from .tokenizer import MODEL_REVISION, verified_snapshot

_ALIGNMENT = 128  # BF16 elements, aligning parameter starts to 256 bytes.
_MANIFEST_LIMIT = 4096
_SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL


@dataclass(frozen=True)
class ParameterLayout:
    names: tuple[str, ...]
    shape: tuple[int, ...]
    slab: int
    offset: int


@dataclass(frozen=True)
class WeightLayout:
    parameters: tuple[ParameterLayout, ...]
    sizes: tuple[int, ...]

    def identity(self) -> str:
        description = [(p.names, p.shape, p.slab, p.offset) for p in self.parameters]
        return hashlib.sha256(json.dumps((description, self.sizes)).encode()).hexdigest()


def weight_layout(model: nn.Module) -> WeightLayout:
    aliases: dict[int, list[str]] = {}
    shapes: dict[int, tuple[int, ...]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(param), []).append(name)
        shapes[id(param)] = tuple(param.shape)
    sizes: list[int] = [0]
    entries = []
    for key, names in sorted(aliases.items(), key=lambda item: item[1][0]):
        shape = shapes[key]
        count = prod(shape)
        if not 0 < count <= MAX_SLAB_BYTES // 2:
            raise ValueError(f"parameter {names[0]} exceeds one HIP IPC slab")
        offset = (sizes[-1] + _ALIGNMENT - 1) // _ALIGNMENT * _ALIGNMENT
        if offset + count > MAX_SLAB_BYTES // 2:
            sizes.append(0)
            offset = 0
        entries.append(ParameterLayout(tuple(names), shape, len(sizes) - 1, offset))
        sizes[-1] = offset + count
    if not entries:
        raise ValueError("cannot share a model without parameters")
    return WeightLayout(tuple(entries), tuple(sizes))


def _slice(views: list[torch.Tensor], entry: ParameterLayout) -> torch.Tensor:
    return views[entry.slab].narrow(0, entry.offset, prod(entry.shape)).view(entry.shape)


def bind_weights(model: nn.Module, layout: WeightLayout, views: list[torch.Tensor]) -> None:
    if tuple(view.numel() for view in views) != layout.sizes or any(
        view.ndim != 1 or view.dtype != torch.bfloat16 or not view.is_contiguous() for view in views
    ):
        raise ValueError("weight views do not match the BF16 slab layout")
    for entry in layout.parameters:
        view = _slice(views, entry)
        parameter = nn.Parameter(view, requires_grad=False)
        if parameter.data_ptr() != views[entry.slab].data_ptr() + entry.offset * 2:
            raise RuntimeError("parameter did not alias its imported weight slab")
        for qualified in entry.names:
            module, _, name = qualified.rpartition(".")
            model.get_submodule(module).register_parameter(name, parameter)


def _qwen(source: Path) -> Qwen2ForCausalLM:
    config = Qwen2Config.from_pretrained(source, local_files_only=True, dtype=torch.bfloat16)
    with torch.device("meta"):
        model = Qwen2ForCausalLM(config)
    model.tie_weights()
    return model.eval()


def _identity(layout: WeightLayout, device: torch.device) -> dict[str, object]:
    return {
        "revision": MODEL_REVISION,
        "device": str(torch.cuda.get_device_properties(device).uuid),
        "layout": layout.identity(),
        "sizes": list(layout.sizes),
    }


class WeightSlabs:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.slabs: list[HipIpcSlab] = []

    @property
    def nbytes(self) -> int:
        return sum(slab.nbytes for slab in self.slabs)

    def close(self) -> None:
        while self.slabs:
            self.slabs[-1].close()
            self.slabs.pop()

    def publish(self, model_dir: str) -> int:
        source = verified_snapshot(model_dir, ("config.json", "model.safetensors"))
        layout = weight_layout(_qwen(source))
        with safe_open(source / "model.safetensors", framework="pt", device="cpu") as weights:
            remaining = set(weights.keys())
            for size in layout.sizes:
                self.slabs.append(HipIpcSlab((size,), self.device))
            views = [slab.tensor() for slab in self.slabs]
            try:
                for entry in layout.parameters:
                    keys = remaining.intersection(entry.names)
                    if len(keys) != 1:
                        raise ValueError(f"unexpected checkpoint aliases for {entry.names[0]}")
                    tensor = weights.get_tensor(keys.pop())
                    if tensor.shape != entry.shape or tensor.dtype != torch.bfloat16:
                        raise ValueError(f"unexpected BF16 checkpoint tensor for {entry.names[0]}")
                    _slice(views, entry).copy_(tensor)
                    remaining.difference_update(entry.names)
                if remaining:
                    raise ValueError("unexpected checkpoint tensors")
            finally:
                views.clear()

        document = _identity(layout, self.device)
        document["handles"] = [slab.export_handle().hex() for slab in self.slabs]
        payload = json.dumps(document).encode()
        if len(payload) > _MANIFEST_LIMIT:
            raise ValueError("IPC weight manifest exceeds size limit")
        fd = os.memfd_create("litemaas-weights", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
        try:
            if os.write(fd, payload) != len(payload):
                raise OSError("short write of IPC weight manifest")
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, _SEALS)
        except BaseException:
            os.close(fd)
            raise
        return fd

    def load(self, model_dir: str | None, fd: int) -> Qwen2ForCausalLM:
        if fcntl.fcntl(fd, fcntl.F_GET_SEALS) & _SEALS != _SEALS:
            raise ValueError("IPC weight manifest must be sealed")
        if not 0 < os.fstat(fd).st_size <= _MANIFEST_LIMIT:
            raise ValueError("invalid IPC weight manifest size")
        document = json.loads(os.pread(fd, _MANIFEST_LIMIT, 0))
        source = verified_snapshot(model_dir, ("config.json", "generation_config.json"))
        model = _qwen(source)
        layout = weight_layout(model)
        if not isinstance(document, dict):
            raise ValueError("invalid IPC weight manifest")
        handles = document.pop("handles", None)
        if (document != _identity(layout, self.device) or not isinstance(handles, list)
                or len(handles) != len(layout.sizes)
                or any(not isinstance(handle, str) or len(handle) != 128 for handle in handles)):
            raise ValueError("IPC weight offer does not match the device, model and layout")
        for size, handle in zip(layout.sizes, handles, strict=True):
            self.slabs.append(HipIpcSlab((size,), self.device, handle=bytes.fromhex(handle)))
        bind_weights(model, layout, [slab.tensor() for slab in self.slabs])
        model.model.rotary_emb = Qwen2RotaryEmbedding(model.config, device=self.device)
        model.generation_config = GenerationConfig.from_pretrained(source, local_files_only=True)
        if any(tensor.device != self.device for tensor in (*model.parameters(), *model.buffers())):
            raise ValueError("IPC model has parameters or buffers outside the selected GPU")
        return model.eval()
