"""Capability discovery is based on inspection, not architecture assumptions."""

from __future__ import annotations

from dynamic_moe_system.model_integration import discover_moe_capabilities
from dynamic_moe_system.test_pipeline import MockMoEModel


def test_discovery_reports_real_structure_and_limits():
    model = MockMoEModel(vocab_size=64, hidden_dim=16, num_experts=4)
    capabilities = discover_moe_capabilities(model)
    assert capabilities.num_moe_layers == 2
    assert capabilities.experts_per_layer == [4, 4]
    assert capabilities.weight_format == "modular_modulelist"
    assert capabilities.supports_dynamic_surgery is True
    assert capabilities.supports_inference is True
    assert capabilities.total_parameters > 0
    assert capabilities.expert_parameters > 0
    assert "top_k_not_declared_in_config" in capabilities.limitations
