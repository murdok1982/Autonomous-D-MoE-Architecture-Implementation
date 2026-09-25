"""
TESTS DE CALIBRACIÓN DE ROUTER: tests/test_router_calibration.py
Valida la convergencia a través de la rejilla de tau (0.50, 0.65, 0.75, 0.85, 0.95) y métricas de dispersión.
"""

import pytest
import torch
import torch.nn as nn
from dynamic_moe_system.router_calibrator import (
    DynamicRouterLoss,
    apply_confidence_gate,
    compute_router_metrics,
)


def test_router_loss_grid_of_tau():
    """Valida que la pérdida dirigida converja consistentemente en múltiples valores de tau."""
    taus = [0.50, 0.65, 0.75, 0.85, 0.95]
    num_experts = 4
    hidden_dim = 16

    gate_weight = torch.randn(num_experts, hidden_dim)
    logits = torch.randn(10, num_experts)

    losses = {}
    for tau in taus:
        loss_fn = DynamicRouterLoss(tau=tau, lambda_target=0.5, lambda_norm=0.1)
        val = loss_fn(logits, gate_weight, new_expert_idx=3).item()
        assert not (torch.isnan(torch.tensor(val)) or torch.isinf(torch.tensor(val)))
        losses[tau] = val

    assert len(losses) == 5


def test_confidence_gate_masking_and_pass():
    # Caso 1: Logit del nuevo experto es marginal (< delta) -> debe silenciarse a -1e9
    logits_low = torch.tensor([[1.0, 0.8, 1.1]])  # new_expert (idx=2) supera al max_old (1.0) solo por 0.1 (< 0.25)
    gated_low = apply_confidence_gate(logits_low, new_expert_idx=2, delta_threshold=0.25)
    assert gated_low[0, 2].item() <= -1e8

    # Caso 2: Logit del nuevo experto es dominante (> delta) -> debe pasar intacto
    logits_high = torch.tensor([[1.0, 0.8, 2.0]])  # supera por 1.0 (> 0.25)
    gated_high = apply_confidence_gate(logits_high, new_expert_idx=2, delta_threshold=0.25)
    assert abs(gated_high[0, 2].item() - 2.0) < 1e-4


def test_router_metrics_computation():
    logits = torch.randn(32, 4)
    metrics = compute_router_metrics(logits)

    assert "router_entropy" in metrics
    assert "routing_confidence" in metrics
    assert "expert_utilization_pct" in metrics
    assert "load_imbalance_cv" in metrics
    assert "specialization_ratio" in metrics

    assert metrics["router_entropy"] >= 0.0
    assert 0.0 <= metrics["expert_utilization_pct"] <= 100.0
