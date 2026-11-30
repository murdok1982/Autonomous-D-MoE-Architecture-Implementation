"""Advanced routing strategies, multi-objective scoring and health fallback."""

from __future__ import annotations

import torch

from dynamic_moe_system.config import RoutingConfig
from dynamic_moe_system.routing import (
    ExpertRuntimeStats,
    MultiObjectiveStrategy,
    RoutingHealthMonitor,
    RoutingPolicyComparator,
    build_strategy,
)


def test_all_strategies_produce_valid_normalised_routes():
    logits = torch.randn(16, 6)
    for name in ("top_k", "hierarchical", "load_aware", "confidence_aware", "domain_aware", "adaptive"):
        decision = build_strategy(name, RoutingConfig(top_k=2, max_top_k=4)).route(logits)
        assert decision.indices.shape[0] == 16
        assert decision.k >= 1
        assert torch.allclose(decision.weights.sum(dim=-1), torch.ones(16), atol=1e-4)


def test_load_aware_penalises_saturated_expert():
    router = build_strategy("load_aware", RoutingConfig(top_k=1))
    biased = torch.tensor([[100.0, 0.0, 0.0]])
    first = router.route(biased)
    # Simulate a saturated expert deterministically (measured over a window).
    router._counts = torch.tensor([1000.0, 0.0, 0.0])
    router._total = 1000
    after = router.route(biased)
    assert first.indices.item() == 0
    # Once expert 0 reaches saturation the auxiliary penalty must change routing.
    assert after.indices.item() != 0


def test_multiobjective_excludes_unavailable_expert():
    router = MultiObjectiveStrategy(RoutingConfig(dynamic_top_k=False, top_k=1))
    logits = torch.tensor([[100.0, 1.0, 1.0]])
    decision = router.route(
        logits,
        context={0: ExpertRuntimeStats(available=False)},
    )
    # The context must be keyed as expert_stats; an invalid context must not mask.
    assert decision.indices.item() == 0
    decision = router.route(
        logits,
        context={"expert_stats": {0: ExpertRuntimeStats(available=False)}},
    )
    assert decision.indices.item() != 0


def test_health_monitor_detects_collapse_and_fallback():
    monitor = RoutingHealthMonitor(num_experts=4, window=32)
    for _ in range(32):
        monitor.record(torch.zeros(8, 1, dtype=torch.long), entropy=0.01)
    health = monitor.health()
    assert "expert_saturation" in health["issues"]
    assert health["fallback_recommended"]
    fallback = monitor.fallback_route(torch.randn(4, 4))
    assert torch.allclose(fallback.weights.sum(dim=-1), torch.ones(4), atol=1e-5)


def test_policy_comparator_records_each_strategy():
    results = RoutingPolicyComparator().compare(torch.randn(8, 5))
    assert set(results) == {"top_k", "hierarchical", "load_aware", "confidence_aware", "adaptive"}
    assert all("router_entropy" in metrics for metrics in results.values())
