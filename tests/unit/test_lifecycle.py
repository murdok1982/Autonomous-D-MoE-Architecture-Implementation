"""P4: expert lifecycle state machine and recovery."""

from __future__ import annotations

import os

import pytest
import torch

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.lifecycle import (
    ExpertLifecycleManager,
    ExpertState,
    InvalidTransitionError,
)
from dynamic_moe_system.test_pipeline import MockMoEModel


def _active_manager(tmp_path):
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    manager = ExpertLifecycleManager(
        state_path=os.path.join(tmp_path, "registry.json"),
        checkpoint_dir=os.path.join(tmp_path, "experts"),
    )
    manager.register("cuda:2", layer=0, index=2, domain="cuda")
    manager.transition("cuda:2", ExpertState.INITIALIZED)
    manager.transition("cuda:2", ExpertState.TRAINING)
    manager.transition("cuda:2", ExpertState.EVALUATING)
    manager.transition("cuda:2", ExpertState.ACTIVE)
    return model, adapter, manager


def test_invalid_transition_is_rejected(tmp_path):
    _, _, manager = _active_manager(tmp_path)
    with pytest.raises(InvalidTransitionError):
        manager.transition("cuda:2", ExpertState.TRAINING)


def test_retire_and_recover_restore_weights(tmp_path):
    model, adapter, manager = _active_manager(tmp_path)
    expert = model.layers[0].moe_block.experts[2]
    before = [parameter.detach().clone() for parameter in expert.parameters()]

    checkpoint = manager.retire("cuda:2", adapter)
    assert os.path.exists(checkpoint)
    assert manager.records["cuda:2"].state == ExpertState.RETIRED.value

    with torch.no_grad():
        for parameter in expert.parameters():
            parameter.zero_()

    record = manager.recover("cuda:2", adapter)
    assert record.state == ExpertState.ACTIVE.value
    for original, restored in zip(before, expert.parameters(), strict=False):
        assert torch.equal(original, restored.detach())

    manager2 = ExpertLifecycleManager(
        state_path=manager.state_path,
        checkpoint_dir=manager.checkpoint_dir,
    )
    assert manager2.records["cuda:2"].state == ExpertState.ACTIVE.value
