"""Share Qwen4's resident Q4_K routed-expert matrix between trusted local workers.

Use only on a private spawn Pipe. Torch's multiprocessing reducer pickles a HIP
IPC capability and lifetime metadata, never the packed bytes. Keep the owner
model alive through importer exit. The receiver must not forward the mapping.
Slabs are read-only by runtime contract, not protected against a hostile worker.
"""

import hashlib
import json
from multiprocessing.reduction import ForkingPickler

import torch

from .gguf import Qwen4GGUF
from .qwen4 import PackedExpertCache, ReferenceModel

MAX_EXPERT_OFFER = 16 * 1024


def _identity(checkpoint: Qwen4GGUF, device: torch.device) -> bytes:
    if not torch.version.hip or device.type != "cuda" or device.index != torch.cuda.current_device():
        raise ValueError("expert sharing requires the selected ROCm device")
    # Compare the actual open files, even when a path was replaced after mmap.
    # Both workers must use the same immutable local shards and device ordinal.
    manifest = (
        "q4k-layer-expert-gate-up-down-v1", torch.__version__, device.index,
        str(torch.cuda.get_device_properties(device).uuid),
        [shard.file_identity for shard in checkpoint.shards],
    )
    return hashlib.sha256(json.dumps(manifest).encode()).digest()


def export_experts(model: ReferenceModel) -> bytes:
    """Produce a fresh single-consumer descriptor for a fully staged model."""
    packed = model.experts
    if not isinstance(packed, PackedExpertCache) or not packed.can_export:
        raise ValueError("only the owner of a complete resident expert slab can export")
    identity = _identity(model.weights.checkpoint, packed.slab.device)
    torch.cuda.synchronize(packed.slab.device)
    offer = identity + bytes(ForkingPickler.dumps(packed.slab))
    if len(offer) > MAX_EXPERT_OFFER:
        raise RuntimeError("oversized IPC expert descriptor")
    return offer


def import_experts(offer: bytes, checkpoint: Qwen4GGUF, device: torch.device) -> torch.Tensor:
    """Open a trusted Pipe offer once. Pass directly to load_reference(shared_experts=...)."""
    identity = _identity(checkpoint, device)
    if not len(identity) < len(offer) <= MAX_EXPERT_OFFER or not offer.startswith(identity):
        raise ValueError("incompatible IPC expert descriptor, checkpoint or device")
    slab = ForkingPickler.loads(offer[len(identity):])
    # The loader also checks the exact per-layer slot count and width from GGUF.
    if (not isinstance(slab, torch.Tensor) or slab.device != device or slab.dtype != torch.uint8
            or slab.ndim != 2 or not slab.is_contiguous() or not slab.numel()):
        raise ValueError("expected a resident Q4_K expert slab")
    return slab
