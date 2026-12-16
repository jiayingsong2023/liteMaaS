"""Run paired M12 trials on a private, initially cold copy of the PLE table."""

import argparse
from contextlib import contextmanager
from copy import copy
import gc
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
from tempfile import TemporaryFile
from typing import BinaryIO, Iterator
from unittest.mock import patch

import torch

from m9_baseline import load_model
from m12_arrivals import references
from m12_controls import metadata
from run_m12_continuous import collect
from mini_pd_engine.gguf import Qwen4GGUF

PLE = "per_layer_token_embd.weight"


def copy_table(checkpoint: Qwen4GGUF, target: BinaryIO) -> str:
    """Preserve the shard offset and page alignment with a sparse prefix."""
    owner = checkpoint._owners[PLE]
    tensor = owner.tensors[PLE]
    start = owner.header.data_offset + tensor.offset
    target.seek(start)
    digest = sha256()
    block = 8 << 20
    for offset in range(0, tensor.nbytes, block):
        size = min(block, tensor.nbytes-offset)
        with owner.tensor_bytes(PLE, offset=offset, size=size) as data:
            digest.update(data)
            if target.write(data) != size:
                raise OSError("short PLE copy")
    target.flush()
    os.fsync(target.fileno())
    target.seek(start)
    check = sha256()
    while data := target.read(block):
        check.update(data)
    if digest.digest() != check.digest():
        raise ValueError("private PLE digest mismatch")
    return digest.hexdigest()


@contextmanager
def cold_table(checkpoint: Qwen4GGUF, private: BinaryIO) -> Iterator[None]:
    # Evict only our unlinked temporary file. Never advise the model's own shards.
    if os.fstat(private.fileno()).st_nlink:
        raise ValueError("expected an unlinked private PLE copy")
    os.posix_fadvise(private.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    owner = copy(checkpoint._owners[PLE])
    with mmap.mmap(private.fileno(), 0, access=mmap.ACCESS_READ) as mapping:
        owner._mapping = mapping
        with patch.dict(checkpoint._owners, {PLE: owner}):
            yield


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("model", "config", "output", "controls", "extra"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.set_defaults(context_tokens=32768, jobs=24, seconds=0, faults=False, seed=1215,
                        reuse_graph_warmup=True)
    args = parser.parse_args()
    refs = references(args.controls, args.extra, metadata(args))
    args.output.mkdir(parents=True, exist_ok=True)
    with load_model(args) as model, TemporaryFile(dir=args.output) as private:
        checkpoint = model.weights.checkpoint
        digest = copy_table(checkpoint, private)
        for name in ("round-audit", "hint-audit", "round-1", "hint-1", "hint-2", "round-2", "round-3", "hint-3"):
            model.weights.prefetch_ple = name.startswith("hint")
            args.trace_ple = args.audit = name.endswith("audit")
            gc.collect()
            torch.cuda.synchronize()
            with cold_table(checkpoint, private):
                result = collect(args, model, refs)
            result.update(private_ple_sha256=digest, private_ple_bytes=checkpoint.tensors[PLE].nbytes)
            (args.output/f"{name}.json").write_text(json.dumps(result, separators=(",", ":"))+"\n")
            print(name, result["elapsed_ns"]/1e9, digest, flush=True)


if __name__ == "__main__":
    main()
