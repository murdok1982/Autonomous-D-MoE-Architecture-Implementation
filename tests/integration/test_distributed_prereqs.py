"""Distributed prerequisites: real gloo smoke and verified checkpoint shards."""

from __future__ import annotations

import json
import subprocess
import sys

import torch

from dynamic_moe_system.distributed import (
    ExpertPlacementPlanner,
    ShardError,
    load_sharded,
    save_sharded,
)


def test_sharded_checkpoint_round_trip_is_exact(tmp_path):
    tensors = {
        "a": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "b": torch.ones(5, dtype=torch.bfloat16),
        "c": torch.randn(2, 2),
    }
    save_sharded(tensors, str(tmp_path), world_size=3)
    loaded = load_sharded(str(tmp_path))
    assert set(loaded) == set(tensors)
    for name in tensors:
        assert torch.equal(loaded[name], tensors[name])


def test_shard_corruption_is_detected(tmp_path):
    import pytest

    save_sharded({"a": torch.ones(4)}, str(tmp_path), world_size=2)
    # Corrupt one shard but keep manifest intact.
    with open(tmp_path / "shard-00000.safetensors", "r+b") as handle:
        handle.seek(20)
        handle.write(b"\x01")
    with pytest.raises((ShardError, RuntimeError, ValueError)):
        load_sharded(str(tmp_path))


def test_placement_plan_balances_and_never_loses_experts():
    planner = ExpertPlacementPlanner(world_size=2, replication_factor=2)
    plan = planner.plan({"e0": 0.5, "e1": 0.3, "e2": 0.2})
    assert len(plan.placements) == 3
    assert 0.0 <= plan.balance_score <= 1.0
    assert all(placement.replicas for placement in plan.placements)
    assert plan.to_dict()["scope"] == "PLANNED_NOT_EXECUTED"


def test_gloo_two_process_smoke_is_real(tmp_path):
    output = tmp_path / "dist.json"
    result = subprocess.run(
        [sys.executable, "-m", "dynamic_moe_system.distributed.smoke", "--world-size", "2", "--output", str(output)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert [worker["reduced_value"] for worker in payload["workers"]] == [3.0, 3.0]
