"""P1: controlled neurogenesis."""

from __future__ import annotations

import os

import torch

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.config import NeurogenesisConfig
from dynamic_moe_system.neurogenesis import (
    ExpertFactory,
    ExpertRegistry,
    NoveltyObservation,
    SpecializationAnalyzer,
)
from dynamic_moe_system.test_pipeline import MockMoEModel


def test_hysteresis_prevents_premature_creation():
    analyzer = SpecializationAnalyzer(NeurogenesisConfig(create_threshold=0.7, patience=2, min_evidence=2))
    observation = NoveltyObservation(score=0.9, evidence_count=2, domain="cuda")
    first = analyzer.observe(observation, current_experts=2)
    second = analyzer.observe(observation, current_experts=2)
    assert first.create_expert is False
    assert first.reason == "hysteresis_not_reached"
    assert second.create_expert is True


def test_insufficient_evidence_and_capacity_block_creation():
    analyzer = SpecializationAnalyzer(NeurogenesisConfig(create_threshold=0.5, patience=1, min_evidence=3))
    verdict = analyzer.observe(
        NoveltyObservation(score=0.9, evidence_count=1, domain="cuda"), current_experts=2
    )
    assert verdict.create_expert is False
    assert verdict.reason == "insufficient_evidence"

    analyzer2 = SpecializationAnalyzer(NeurogenesisConfig(create_threshold=0.5, patience=1, min_evidence=1))
    verdict2 = analyzer2.observe(
        NoveltyObservation(score=0.9, evidence_count=1, domain="cuda"), current_experts=8, max_experts=8
    )
    assert verdict2.create_expert is False
    assert verdict2.reason == "capacity_exhausted"


def test_factory_creates_expert_and_respects_registry_capacity(tmp_path):
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    registry = ExpertRegistry(os.path.join(tmp_path, "registry.json"), max_total=1)
    factory = ExpertFactory(registry, initializer="clone_base_with_noise")

    first = factory.create(adapter, domain="cuda", seed=7)
    assert first.created is True
    assert first.expert_index == 2
    assert adapter.get_num_experts(0) == 3
    assert len(registry.records) == 1

    second = factory.create(adapter, domain="cuda")
    assert second.created is False
    assert adapter.get_num_experts(0) == 3

    # Clone+noise initialisation must differ from the source expert.
    source = model.layers[0].moe_block.experts[0][0].weight
    new = model.layers[0].moe_block.experts[2][0].weight
    assert not torch.equal(source, new)
