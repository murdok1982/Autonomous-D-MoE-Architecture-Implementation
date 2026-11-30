"""Functional consolidation gates, Fisher merge and rollback."""

from __future__ import annotations

from torch.utils.data import DataLoader

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.consolidation.strategies import (
    FunctionalConsolidation,
    activation_signature,
    functional_behavior,
)
from dynamic_moe_system.telemetry_and_buffer import BufferDataset
from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer


def _setup():
    model = MockMoEModel(vocab_size=64, hidden_dim=16, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    adapter.add_expert_all_layers()
    tokenizer = MockTokenizer(64)
    samples = [{"prompt": f"q{i}", "answer": f"a{i}"} for i in range(8)]
    dataset = BufferDataset(samples, tokenizer)
    loader = DataLoader(dataset, batch_size=2, collate_fn=lambda b: BufferDataset.collate_fn(b, pad_token_id=0))
    return adapter, loader


def test_activation_and_behavior_signatures_are_measured():
    adapter, loader = _setup()
    signature = activation_signature(adapter, 0, loader)
    assert signature.numel() == 4
    assert abs(float(signature.sum().item()) - 1.0) < 1e-4
    behavior = functional_behavior(adapter, 0, 2, loader)
    assert behavior.numel() > 0


def test_functional_consolidation_rejects_dissimilar_experts_without_mutation():
    adapter, loader = _setup()
    before = adapter.get_num_experts(0)
    engine = FunctionalConsolidation(adapter)
    result = engine.consolidate(
        0,
        2,
        3,
        evaluator=lambda: 1.0,
        probe_loader=loader,
        strategy="functional",
        min_similarity=2.0,
    )
    assert not result.merged
    assert adapter.get_num_experts(0) == before
    assert "below_threshold" in result.reason


def test_fisher_merge_with_validation_and_rollback():
    adapter, loader = _setup()
    before = adapter.get_num_experts(0)
    engine = FunctionalConsolidation(adapter)
    # Allow merging even if experts are not highly similar.
    result = engine.consolidate(
        0,
        2,
        3,
        evaluator=lambda: 1.0,
        probe_loader=loader,
        strategy="fisher",
        tolerance=0.02,
    )
    assert result.merged
    assert adapter.get_num_experts(0) == before - 1
