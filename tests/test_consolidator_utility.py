"""
TESTS DE CONSOLIDACIÓN Y UTILIDAD: tests/test_consolidator_utility.py
Valida el cálculo del Expert Utility Score, protección de expertos fundacionales y fusión.
"""

import pytest
import torch
import torch.nn as nn
from dynamic_moe_system.test_pipeline import MockMoEModel
from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon
from dynamic_moe_system.moe_consolidator import MoEConsolidator
from dynamic_moe_system.config import UtilityConfig


def test_utility_scoring_and_base_protection():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    DynamicMoESurgeon.expand_layers(model)  # Experto 2

    consolidator = MoEConsolidator(model)

    # Los expertos fundacionales 0 y 1 tienen utilidad infinita (999.0)
    assert consolidator.compute_expert_utility(0, 0) == 999.0
    assert consolidator.compute_expert_utility(0, 1) == 999.0

    # El experto dinámico 2 tiene utilidad medible finita
    u2 = consolidator.compute_expert_utility(0, 2, validation_gain=0.1, loss_reduction=0.2)
    assert isinstance(u2, float)
    assert u2 < 999.0


def test_pruning_low_utility_expert():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    DynamicMoESurgeon.expand_layers(model)  # Experto 2
    DynamicMoESurgeon.expand_layers(model)  # Experto 3

    consolidator = MoEConsolidator(model, prune_threshold=0.05)
    # Simular telemetría: experto 2 casi inactivo (< 0.05)
    consolidator.usage_counters[0] = torch.tensor([100.0, 100.0, 1.0, 50.0], dtype=torch.float64)
    consolidator.usage_counters[1] = torch.tensor([100.0, 100.0, 1.0, 50.0], dtype=torch.float64)

    # El experto 2 debe ser podado
    res = consolidator.run_garbage_collection(max_allowed_experts=8)
    assert res["pruned_experts"] == 2  # Una poda por cada capa MoE
    assert len(model.layers[0].moe_block.experts) == 3


def test_cosine_merging_redundant_experts():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    DynamicMoESurgeon.expand_layers(model)  # Experto 2
    DynamicMoESurgeon.expand_layers(model)  # Experto 3

    consolidator = MoEConsolidator(model)
    # Fusión con alpha = 0.5
    success = consolidator.merge_two_experts(layer_idx=0, idx_a=2, idx_b=3, alpha=0.5)
    assert success is True
    assert len(model.layers[0].moe_block.experts) == 3
