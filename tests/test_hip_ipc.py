import pytest
import torch

from mini_pd_engine.hip_ipc import HipIpcSlab
from mini_pd_engine.ipc_experiment import run_hip_ipc
from mini_pd_engine.paged_cache import BlockPool, PagedCache


def test_adopt_prefix_uses_original_pages_and_preserves_tail() -> None:
    device = torch.device("cpu")
    backing = torch.zeros((2, 2, 1, 2, 4, 3), device=device)

    def pool() -> BlockPool:
        return BlockPool(
            capacity=2, block_size=4, num_layers=2, num_kv_heads=1,
            head_dim=3, dtype=torch.float32, device=device, storage=backing,
        )

    source = PagedCache(pool(), 8)
    keys = torch.arange(15, dtype=torch.float32).reshape(1, 1, 5, 3)
    for layer in range(2):
        source.append_layer(layer, keys + layer, -keys - layer)
    destination_pool = pool()
    destination = PagedCache.adopt_prefix(destination_pool, 8, 5)
    assert [destination.get_seq_length(layer) for layer in range(2)] == [5, 5]
    assert torch.equal(destination.read_slice(1, 0, 0, 0, 5), keys + 1)
    marker = torch.full((1, 1, 1, 3), 88.0)
    destination.append_layer(1, marker, -marker)
    assert torch.equal(backing[1, 0, 0, 1, 1], marker.flatten())
    assert not backing[1, 0, 0, 1, 2:].any()
    with pytest.raises(ValueError, match="fresh dedicated pool"):
        PagedCache.adopt_prefix(destination_pool, 8, 5)
    destination.close()
    source.close()
    assert destination_pool.free_blocks == 2


@pytest.mark.skipif(not torch.version.hip or not torch.cuda.is_available(), reason="requires ROCm")
def test_hip_slab_close_waits_for_last_torch_alias() -> None:
    device = torch.device("cuda", torch.cuda.current_device())
    slab = HipIpcSlab((2, 16), device)
    tensor = slab.tensor()
    tensor.fill_(3)
    alias = tensor[:, 2:]
    del tensor
    assert alias.sum().item() == 84
    assert len(slab.export_handle()) == 64
    with pytest.raises(RuntimeError, match="live Torch views"):
        slab.close()
    with pytest.raises(RuntimeError, match="already has a Torch view"):
        slab.tensor()
    del alias
    slab.close()
    slab.close()
    with pytest.raises(RuntimeError, match="closed"):
        slab.tensor()


@pytest.mark.parametrize(("ids", "limit", "mode"), [
    ((), 32, "decode"), ((1,), 1, "decode"), ((1,), 32, "unknown"),
])
def test_bad_ipc_request_fails_before_starting_workers(ids: tuple[int, ...], limit: int, mode: str) -> None:
    with pytest.raises(ValueError, match="invalid IPC experiment"):
        run_hip_ipc(None, ids, limit, action=mode)
