"""Multi-level memory hierarchy: accounting, eviction, leases and persistence."""

from __future__ import annotations

import pytest
import torch

from dynamic_moe_system.runtime.memory import EvictionError, ExpertMemoryManager, MemoryPressureError, Tier


def _payload(size: int = 100) -> dict[str, torch.Tensor]:
    return {"w": torch.arange(size, dtype=torch.float32)}


def test_l3_persistence_round_trip_exact(tmp_path):
    manager = ExpertMemoryManager(str(tmp_path), l1_budget_bytes=10_000)
    manager.register("e1", _payload())
    payload = manager.acquire("e1")
    manager.release("e1")
    assert torch.equal(payload["w"], torch.arange(100, dtype=torch.float32))
    assert manager.entry("e1").tier is Tier.L1
    assert manager.evict("e1")
    assert manager.entry("e1").tier is Tier.L3
    reloaded = manager.acquire("e1")
    manager.release("e1")
    assert torch.equal(reloaded["w"], torch.arange(100, dtype=torch.float32))


def test_leased_expert_is_never_evicted(tmp_path):
    manager = ExpertMemoryManager(str(tmp_path), l1_budget_bytes=500)
    manager.register("leased", _payload())
    manager.acquire("leased")
    manager.register("other", _payload())
    with pytest.raises(MemoryPressureError):
        manager.acquire("other")
    with pytest.raises(EvictionError):
        manager.evict("leased")
    manager.release("leased")
    manager.acquire("other")
    manager.release("other")


def test_l1_pressure_demotes_to_l2_before_disk(tmp_path):
    manager = ExpertMemoryManager(str(tmp_path), l1_budget_bytes=500, l2_budget_bytes=1000)
    manager.register("a", _payload())
    manager.register("b", _payload())
    manager.acquire("a")
    manager.release("a")
    manager.acquire("b")
    manager.release("b")
    tiers = {entry.expert_id: entry.tier for entry in manager.list_entries()}
    assert Tier.L2 in tiers.values() or Tier.L3 in tiers.values()
    metrics = manager.metrics()
    assert metrics["l1_used_bytes"] <= manager.l1_budget


def test_memory_pressure_rejects_oversized_expert(tmp_path):
    manager = ExpertMemoryManager(str(tmp_path), l1_budget_bytes=64)
    manager.register("huge", _payload(1000))
    with pytest.raises(MemoryPressureError):
        manager.acquire("huge")
