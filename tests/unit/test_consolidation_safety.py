"""P5: consolidation validates results and rolls back regressions."""

from __future__ import annotations

import torch

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.consolidation import ConsolidationEngine
from dynamic_moe_system.test_pipeline import MockMoEModel


def _four_expert_model():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    adapter.add_expert_all_layers()
    for layer in model.layers:
        experts = layer.moe_block.experts
        for source, target in zip(experts[2].parameters(), experts[3].parameters(), strict=False):
            target.data.copy_(source.data)
    return model, adapter


def test_redundancy_detection():
    model, adapter = _four_expert_model()
    engine = ConsolidationEngine(adapter, merge_threshold=0.999)
    pairs = engine.find_redundant(0, min_similarity=0.999)
    assert any(pair[0] == 2 and pair[1] == 3 for pair in pairs)


def test_regressing_merge_is_rolled_back():
    model, adapter = _four_expert_model()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    engine = ConsolidationEngine(adapter)
    values = iter([1.0, 2.0])
    result = engine.merge_with_validation(
        layer_idx=0,
        idx_a=2,
        idx_b=3,
        evaluator=lambda: next(values),
        tolerance=0.02,
    )
    assert result.merged is False
    assert result.rolled_back is True
    assert adapter.get_num_experts(0) == 4
    after = model.state_dict()
    for name, tensor in before.items():
        assert torch.equal(tensor, after[name]), f"rollback mismatch in {name}"


def test_safe_merge_is_committed_on_all_layers():
    model, adapter = _four_expert_model()
    engine = ConsolidationEngine(adapter)
    values = iter([1.0, 0.9])
    result = engine.merge_with_validation(
        layer_idx=0,
        idx_a=2,
        idx_b=3,
        evaluator=lambda: next(values),
        tolerance=0.02,
        all_layers=True,
    )
    assert result.merged is True
    assert adapter.get_num_experts(0) == 3
    assert adapter.get_num_experts(1) == 3
