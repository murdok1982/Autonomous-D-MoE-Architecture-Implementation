"""P0.11: atomic multi-layer surgery with rollback."""

from __future__ import annotations

import copy

import pytest
import torch

from dynamic_moe_system.adapters import SurgeryError, get_moe_adapter
from dynamic_moe_system.test_pipeline import MockMoEModel


def _assert_state_equal(model, snapshot):
    current = model.state_dict()
    assert set(current) == set(snapshot)
    for name, tensor in snapshot.items():
        assert torch.equal(tensor, current[name]), f"state mismatch in {name}"


def test_add_all_layers_rolls_back_on_failure(monkeypatch):
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    snapshot = copy.deepcopy({k: v.clone() for k, v in model.state_dict().items()})
    original_add = adapter.add_expert

    def failing_add(layer_idx):
        if layer_idx == 1:
            raise RuntimeError("injected failure in layer 1")
        return original_add(layer_idx)

    monkeypatch.setattr(adapter, "add_expert", failing_add)
    with pytest.raises(SurgeryError):
        adapter.add_expert_all_layers()

    assert [adapter.get_num_experts(i) for i in range(2)] == [2, 2]
    assert model.config.num_experts == 2
    _assert_state_equal(model, snapshot)


def test_remove_all_layers_returns_false_and_rolls_back(monkeypatch):
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    snapshot = copy.deepcopy({k: v.clone() for k, v in model.state_dict().items()})
    original_remove = adapter.remove_expert

    def failing_remove(layer_idx, expert_idx):
        if layer_idx == 1:
            raise RuntimeError("injected failure in layer 1")
        return original_remove(layer_idx, expert_idx)

    monkeypatch.setattr(adapter, "remove_expert", failing_remove)
    assert adapter.remove_expert_all_layers(2) is False

    assert [adapter.get_num_experts(i) for i in range(2)] == [3, 3]
    _assert_state_equal(model, snapshot)


def test_successful_remove_returns_true_only_when_all_layers_change():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    assert adapter.remove_expert_all_layers(2) is True
    assert [adapter.get_num_experts(i) for i in range(2)] == [2, 2]
