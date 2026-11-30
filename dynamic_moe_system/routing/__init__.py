"""Adaptive routing with dynamic top-k, calibration and load diagnostics."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.nn.functional as F

from dynamic_moe_system.config import RoutingConfig
from dynamic_moe_system.routing.strategies import (
    BaseStrategy,
    ConfidenceAwareStrategy,
    DomainAwareStrategy,
    ExpertRuntimeStats,
    HierarchicalStrategy,
    LoadAwareStrategy,
    MultiObjectiveStrategy,
    RoutingDecision,
    RoutingHealthMonitor,
    RoutingPolicyComparator,
    RoutingStrategyName,
    TopKStrategy,
    build_strategy,
)


class RoutingPolicy(str, Enum):
    TOP_K = "top_k"
    DYNAMIC_TOP_K = "dynamic_top_k"
    CALIBRATED = "calibrated"


@dataclass
class RoutingOutput:
    weights: torch.Tensor
    indices: torch.Tensor
    k: int
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "metrics": self.metrics,
            "indices_shape": list(self.indices.shape),
            "weights_shape": list(self.weights.shape),
        }


class AdaptiveRouter:
    def __init__(self, config: RoutingConfig | None = None) -> None:
        self.config = config or RoutingConfig()

    def calibrate(self, logits: torch.Tensor, strength: float | None = None) -> torch.Tensor:
        """Temperature-like calibration that reduces expert collapse.

        The correction is applied only when one expert dominates the batch; it
        never changes the relative order of logits, only their sharpness.
        """
        strength = self.config.load_balance_strength if strength is None else strength
        if logits.numel() == 0:
            return logits
        num_experts = logits.size(-1)
        if num_experts <= 1:
            return logits
        probs = F.softmax(logits, dim=-1)
        load = probs.reshape(-1, num_experts).mean(dim=0)
        uniform = 1.0 / num_experts
        imbalance = float(((load.max() - uniform) / (1.0 - uniform)).clamp(0.0, 1.0).item())
        factor = max(0.05, 1.0 - strength * imbalance)
        return logits * factor

    def dynamic_k(self, probs: torch.Tensor) -> int:
        num_experts = probs.size(-1)
        if not self.config.dynamic_top_k:
            return max(1, min(self.config.top_k, num_experts))
        entropy = float((-(probs * torch.log(probs + 1e-9)).sum(dim=-1)).mean().item())
        max_entropy = math.log(num_experts) if num_experts > 1 else 1.0
        ratio = min(max(entropy / max_entropy, 0.0), 1.0)
        k = 1 + int(round(ratio * (self.config.max_top_k - 1)))
        return max(1, min(k, self.config.max_top_k, num_experts))

    def route(
        self,
        logits: torch.Tensor,
        policy: RoutingPolicy | str = RoutingPolicy.DYNAMIC_TOP_K,
    ) -> RoutingOutput:
        policy = RoutingPolicy(policy)
        working = logits
        if policy is RoutingPolicy.CALIBRATED:
            working = self.calibrate(logits)
        probs = F.softmax(working, dim=-1)
        flat = probs.reshape(-1, probs.size(-1))
        k = self.dynamic_k(flat) if policy is not RoutingPolicy.TOP_K else min(self.config.top_k, probs.size(-1))
        top_probs, top_indices = torch.topk(flat, k=k, dim=-1)
        normalised = top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-9)

        top_probs_full = torch.zeros_like(flat).scatter(1, top_indices, top_probs)
        load = top_probs_full.mean(dim=0)
        uniform = 1.0 / probs.size(-1)
        imbalance = float(((load - uniform).pow(2).mean().sqrt() / (uniform + 1e-9)).item())
        entropy = float((-(flat * torch.log(flat + 1e-9)).sum(dim=-1)).mean().item())
        confidence = float(top_probs[:, 0].mean().item())
        utilization = float(((load > uniform * 0.5).sum().item()) / probs.size(-1) * 100.0)

        metrics = {
            "router_entropy": round(entropy, 6),
            "routing_confidence": round(confidence, 6),
            "load_imbalance_cv": round(imbalance, 6),
            "expert_utilization_pct": round(utilization, 2),
            "top_k": k,
        }
        return RoutingOutput(
            weights=normalised,
            indices=top_indices,
            k=k,
            metrics=metrics,
        )

    def load_balance_loss(self, logits: torch.Tensor) -> torch.Tensor:
        """Switch-style auxiliary loss: ``n * sum(load_i * mean_prob_i)``."""
        probs = F.softmax(logits, dim=-1)
        flat = probs.reshape(-1, probs.size(-1))
        num_experts = flat.size(-1)
        load = flat.mean(dim=0)
        importance = flat.mean(dim=0)
        return num_experts * (load * importance).sum()


def route_top_k(logits: torch.Tensor, k: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    probs = F.softmax(logits, dim=-1)
    flat = probs.reshape(-1, probs.size(-1))
    top_probs, top_indices = torch.topk(flat, k=min(k, flat.size(-1)), dim=-1)
    return top_probs, top_indices


class RoutingEvaluator:
    """Compare routing policies on identical logits."""

    def __init__(self, router: AdaptiveRouter | None = None) -> None:
        self.router = router or AdaptiveRouter()

    def compare(self, logits: torch.Tensor) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for policy in RoutingPolicy:
            output = self.router.route(logits, policy=policy)
            results[policy.value] = output.metrics
        return results

    @staticmethod
    def summarize(results: dict[str, dict[str, Any]]) -> dict[str, float]:
        if not results:
            return {}
        entropies = [metrics["router_entropy"] for metrics in results.values()]
        confidences = [metrics["routing_confidence"] for metrics in results.values()]
        return {
            "mean_entropy": sum(entropies) / len(entropies),
            "mean_confidence": sum(confidences) / len(confidences),
            "policies": float(len(results)),
        }


__all__ = [
    "AdaptiveRouter",
    "RoutingEvaluator",
    "RoutingOutput",
    "RoutingPolicy",
    "route_top_k",
    "BaseStrategy",
    "ConfidenceAwareStrategy",
    "DomainAwareStrategy",
    "ExpertRuntimeStats",
    "HierarchicalStrategy",
    "LoadAwareStrategy",
    "MultiObjectiveStrategy",
    "RoutingDecision",
    "RoutingHealthMonitor",
    "RoutingPolicyComparator",
    "RoutingStrategyName",
    "TopKStrategy",
    "build_strategy",
]
