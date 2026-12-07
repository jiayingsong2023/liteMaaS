from dataclasses import replace

import pytest
import torch
from transformers import DynamicCache

from mini_pd_engine.cache import CacheManager


def test_handle_moves_ownership_without_copying_kv_storage() -> None:
    manager = CacheManager("shared")
    cache = DynamicCache()
    values = torch.zeros(1, 2, 3, 4)
    cache.update(values, values.clone(), layer_idx=0)
    source = manager.store("request", "attempt", cache)
    keys = manager.get(source, owner="prefill").layers[0].keys

    destination = manager.handoff(source, transfer_id="transfer")
    assert destination.cache_id == source.cache_id
    assert destination.version == source.version + 1
    assert manager.handoff(source, transfer_id="transfer") == destination
    acquired = manager.get(destination, owner="decode")
    assert acquired is cache
    assert acquired.layers[0].keys.data_ptr() == keys.data_ptr()
    assert acquired.get_seq_length() == 3

    for ref in (source, replace(destination, attempt_id="other"), replace(destination, executor_epoch="old")):
        with pytest.raises(ValueError):
            manager.get(ref, owner="decode")
        with pytest.raises(ValueError):
            manager.release(ref)
    with pytest.raises(ValueError):
        manager.get(destination, owner="prefill")
    with pytest.raises(ValueError):
        CacheManager("shared").get(destination, owner="decode")
    with pytest.raises(ValueError):
        manager.handoff(destination, transfer_id="transfer")

    manager.release(destination)
    assert manager.active_count == 0
    with pytest.raises(ValueError):
        manager.handoff(source, transfer_id="transfer")
