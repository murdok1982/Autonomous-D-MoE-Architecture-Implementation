"""P3: adaptive routing behaviour."""

from __future__ import annotations

import torch

from dynamic_moe_system.config import RoutingConfig
from dynamic_moe_system.routing import AdaptiveRouter, RoutingEvaluator, RoutingPolicy


def test_calibration_increases_entropy_under_collapse():
    router = AdaptiveRouter(RoutingConfig(dynamic_top_k=True, max_top_k=4, load_balance_strength=1.0))
    biased = torch.tensor([[10.0, 0.0, 0.0, 0.0]]).repeat(64, 1)
    raw = router.route(biased, policy=RoutingPolicy.DYNAMIC_TOP_K).metrics
    calibrated = router.route(biased, policy=RoutingPolicy.CALIBRATED).metrics
    assert calibrated["router_entropy"] > raw["router_entropy"]
    assert calibrated["routing_confidence"] < raw["routing_confidence"]


def test_dynamic_top_k_adapts_to_entropy():
    router = AdaptiveRouter(RoutingConfig(dynamic_top_k=True, max_top_k=4))
    peaked = torch.tensor([[10.0, 0.0, 0.0, 0.0]]).repeat(8, 1)
    uniform = torch.zeros(8, 4)
    assert router.route(peaked).k == 1
    assert router.route(uniform).k == 4


def test_policy_comparison_reports_all_metrics():
    logits = torch.randn(16, 4)
    router = AdaptiveRouter()
    results = RoutingEvaluator(router).compare(logits)
    assert set(results) == {policy.value for policy in RoutingPolicy}
    for metrics in results.values():
        assert 0.0 <= metrics["router_entropy"]
        assert 0.0 <= metrics["expert_utilization_pct"] <= 100.0
        assert metrics["top_k"] >= 1


def test_load_balance_loss_is_finite():
    router = AdaptiveRouter()
    loss = router.load_balance_loss(torch.randn(32, 4))
    assert torch.isfinite(loss)
    assert float(loss.item()) >= 0.0
