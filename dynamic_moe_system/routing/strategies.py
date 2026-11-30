"""Advanced, interchangeable routing strategies with health monitoring.

The strategies are deterministic given logits and internal state.  Quality,
latency, cost and imbalance weights are calibration parameters, not universal
constants; use ``RoutingCalibration``/experiments to fit them.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.nn.functional as F

from dynamic_moe_system.config import RoutingConfig


class RoutingStrategyName(str, Enum):
    TOP_K = "top_k"
    HIERARCHICAL = "hierarchical"
    LOAD_AWARE = "load_aware"
    CONFIDENCE_AWARE = "confidence_aware"
    DOMAIN_AWARE = "domain_aware"
    ADAPTIVE = "adaptive"


@dataclass
class RoutingDecision:
    weights: torch.Tensor
    indices: torch.Tensor
    k: int
    strategy: str
    metrics: dict[str, float] = field(default_factory=dict)
    scores: torch.Tensor | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "strategy": self.strategy,
            "metrics": dict(self.metrics),
            "indices_shape": list(self.indices.shape),
        }


@dataclass
class ExpertRuntimeStats:
    latency_ms: float = 1.0
    cost: float = 1.0
    uncertainty: float = 0.0
    available: bool = True


class BaseStrategy:
    name = "base"

    def route(self, logits: torch.Tensor, context: dict[str, Any] | None = None) -> RoutingDecision:
        raise NotImplementedError


class TopKStrategy(BaseStrategy):
    name = RoutingStrategyName.TOP_K.value

    def __init__(self, k: int = 2) -> None:
        self.k = k

    def route(self, logits: torch.Tensor, context: dict[str, Any] | None = None) -> RoutingDecision:
        probs = F.softmax(logits.float(), dim=-1)
        flat = probs.reshape(-1, probs.size(-1))
        k = min(self.k, flat.size(-1))
        top_probs, indices = torch.topk(flat, k=k, dim=-1)
        weights = top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-9)
        return RoutingDecision(weights, indices, k, self.name, _metrics(flat, indices, k))


class ConfidenceAwareStrategy(BaseStrategy):
    """Smallest top-k whose cumulative probability reaches a confidence target."""

    name = RoutingStrategyName.CONFIDENCE_AWARE.value

    def __init__(self, threshold: float = 0.85, max_k: int = 4) -> None:
        self.threshold = threshold
        self.max_k = max_k

    def route(self, logits: torch.Tensor, context: dict[str, Any] | None = None) -> RoutingDecision:
        probs = F.softmax(logits.float(), dim=-1)
        flat = probs.reshape(-1, probs.size(-1))
        sorted_probs, sorted_indices = torch.sort(flat, dim=-1, descending=True)
        cumulative = sorted_probs.cumsum(dim=-1)
        # First position per token where cumulative >= threshold.
        reached = cumulative >= self.threshold
        first = reached.float().argmax(dim=-1) + 1
        k = int(first.max().item())
        k = max(1, min(k, self.max_k, flat.size(-1)))
        top_probs = sorted_probs[:, :k]
        indices = sorted_indices[:, :k]
        weights = top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-9)
        return RoutingDecision(weights, indices, k, self.name, _metrics(flat, indices, k))


class LoadAwareStrategy(BaseStrategy):
    """Top-k with an auxiliary load penalty and saturation fallback."""

    name = RoutingStrategyName.LOAD_AWARE.value

    def __init__(self, k: int = 2, strength: float = 0.5, saturation: float = 0.95) -> None:
        self.k = k
        self.strength = strength
        self.saturation = saturation
        self._counts: torch.Tensor | None = None
        self._total = 0

    def _load(self, num_experts: int, device: torch.device) -> torch.Tensor:
        if self._counts is None or self._counts.numel() != num_experts:
            self._counts = torch.zeros(num_experts, device=device)
        total = max(self._total, 1)
        return self._counts / total

    def route(self, logits: torch.Tensor, context: dict[str, Any] | None = None) -> RoutingDecision:
        probs = F.softmax(logits.float(), dim=-1)
        flat = probs.reshape(-1, probs.size(-1))
        load = self._load(flat.size(-1), flat.device)
        adjusted = flat * (1.0 - self.strength * load).clamp(min=0.05)
        saturated = load >= self.saturation
        if bool(saturated.any()):
            if bool(saturated.all()):
                # Everyone is saturated: prefer the least-loaded experts.
                adjusted = adjusted * (1.0 - load).clamp(min=1e-6)
            else:
                adjusted = adjusted.clone()
                adjusted[:, saturated] = -1e9
        k = min(self.k, flat.size(-1))
        top_probs, indices = torch.topk(adjusted, k=k, dim=-1)
        weights = top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-9)
        self._counts = self._load(flat.size(-1), flat.device) * self._total
        self._counts += torch.bincount(indices.flatten(), minlength=flat.size(-1)).float()
        self._total += int(indices.numel())
        return RoutingDecision(
            weights,
            indices,
            k,
            self.name,
            _metrics(F.softmax(adjusted, dim=-1).reshape(-1, flat.size(-1)), indices, k),
        )


class HierarchicalStrategy(BaseStrategy):
    """Two-level routing: choose a group, then top-k inside it."""

    name = RoutingStrategyName.HIERARCHICAL.value

    def __init__(self, k: int = 2, groups: int = 2) -> None:
        self.k = k
        self.groups = groups

    def route(self, logits: torch.Tensor, context: dict[str, Any] | None = None) -> RoutingDecision:
        probs = F.softmax(logits.float(), dim=-1)
        flat = probs.reshape(-1, probs.size(-1))
        num_experts = flat.size(-1)
        groups = max(1, min(self.groups, num_experts))
        boundaries = torch.linspace(0, num_experts, groups + 1, dtype=torch.long)
        group_scores = torch.stack(
            [flat[:, boundaries[i] : boundaries[i + 1]].sum(dim=-1) for i in range(groups)], dim=-1
        )
        chosen = group_scores.argmax(dim=-1)
        indices_list = []
        weights_list = []
        for row in range(flat.size(0)):
            group = int(chosen[row].item())
            start, end = int(boundaries[group]), int(boundaries[group + 1])
            k = min(self.k, end - start)
            values, local = torch.topk(flat[row, start:end], k=k)
            indices_list.append(local + start)
            weights_list.append(values)
        max_k = max(indices.shape[0] for indices in indices_list)
        indices = torch.zeros((flat.size(0), max_k), dtype=torch.long, device=flat.device)
        weights = torch.zeros((flat.size(0), max_k), dtype=flat.dtype, device=flat.device)
        for row, (row_indices, row_weights) in enumerate(zip(indices_list, weights_list, strict=True)):
            indices[row, : row_indices.numel()] = row_indices
            weights[row, : row_weights.numel()] = row_weights
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-9)
        return RoutingDecision(weights, indices, max_k, self.name, _metrics(flat, indices, max_k))


class DomainAwareStrategy(BaseStrategy):
    """Bias routing toward experts with historical affinity for a domain."""

    name = RoutingStrategyName.DOMAIN_AWARE.value

    def __init__(self, k: int = 2, affinity_strength: float = 0.5) -> None:
        self.k = k
        self.affinity_strength = affinity_strength
        self.affinity: dict[str, torch.Tensor] = {}

    def set_affinity(self, domain: str, values: torch.Tensor) -> None:
        self.affinity[domain] = values.float().detach().clone()

    def observe(self, domain: str, indices: torch.Tensor, num_experts: int) -> None:
        counts = torch.bincount(indices.flatten(), minlength=num_experts).float()
        counts = counts / (counts.sum() + 1e-9)
        previous = self.affinity.get(domain)
        self.affinity[domain] = counts if previous is None else 0.9 * previous + 0.1 * counts

    def route(self, logits: torch.Tensor, context: dict[str, Any] | None = None) -> RoutingDecision:
        probs = F.softmax(logits.float(), dim=-1)
        flat = probs.reshape(-1, probs.size(-1))
        domain = (context or {}).get("domain")
        if domain is not None and domain in self.affinity:
            affinity = self.affinity[domain].to(flat.device)
            if affinity.numel() == flat.size(-1):
                flat = flat * (1.0 + self.affinity_strength * affinity.unsqueeze(0))
        k = min(self.k, flat.size(-1))
        top_probs, indices = torch.topk(flat, k=k, dim=-1)
        weights = top_probs / (top_probs.sum(dim=-1, keepdim=True) + 1e-9)
        if domain is not None:
            self.observe(str(domain), indices, flat.size(-1))
        return RoutingDecision(weights, indices, k, self.name, _metrics(probs.reshape(-1, probs.size(-1)), indices, k))


class MultiObjectiveStrategy(BaseStrategy):
    """Quality minus weighted latency/cost/uncertainty/imbalance.

    Expert runtime statistics are passed via ``context["expert_stats"]`` as a
    mapping from expert index to :class:`ExpertRuntimeStats`.  Missing statistics
    default to neutral values; no hidden performance is invented.
    """

    name = RoutingStrategyName.ADAPTIVE.value

    def __init__(self, config: RoutingConfig | None = None) -> None:
        self.config = config or RoutingConfig()

    def route(self, logits: torch.Tensor, context: dict[str, Any] | None = None) -> RoutingDecision:
        context = context or {}
        probs = F.softmax(logits.float(), dim=-1)
        flat = probs.reshape(-1, probs.size(-1))
        num_experts = flat.size(-1)
        stats: dict[int, ExpertRuntimeStats] = context.get("expert_stats", {})
        latency = _stat_vector(stats, num_experts, "latency_ms", flat.device)
        cost = _stat_vector(stats, num_experts, "cost", flat.device)
        uncertainty = -torch.log(flat + 1e-9)
        imbalance = (flat.mean(dim=0) - 1.0 / num_experts).abs().unsqueeze(0)
        latency_n = latency / (latency.max() + 1e-9)
        cost_n = cost / (cost.max() + 1e-9)
        uncertainty_n = uncertainty / (uncertainty.max() + 1e-9)
        imbalance_n = imbalance / (imbalance.max() + 1e-9)
        score = (
            self.config.weight_quality * flat
            - self.config.weight_latency * latency_n.unsqueeze(0)
            - self.config.weight_cost * cost_n.unsqueeze(0)
            - self.config.weight_uncertainty * uncertainty_n
            - self.config.weight_imbalance * imbalance_n
        )
        # Unavailable experts are masked, never silently routed.
        for index, stat in stats.items():
            if 0 <= index < num_experts and not stat.available:
                score[:, index] = -1e9
        k = self._dynamic_k(flat)
        top_scores, indices = torch.topk(score, k=k, dim=-1)
        selected_probs = torch.gather(flat, 1, indices)
        weights = selected_probs / (selected_probs.sum(dim=-1, keepdim=True) + 1e-9)
        metrics = _metrics(flat, indices, k)
        metrics["multiobjective_score_mean"] = round(float(top_scores.mean().item()), 6)
        return RoutingDecision(weights, indices, k, self.name, metrics, scores=score)

    def _dynamic_k(self, probs: torch.Tensor) -> int:
        if not self.config.dynamic_top_k:
            return min(self.config.top_k, probs.size(-1))
        entropy = float((-(probs * torch.log(probs + 1e-9)).sum(dim=-1)).mean().item())
        maximum = math.log(probs.size(-1)) if probs.size(-1) > 1 else 1.0
        ratio = min(max(entropy / maximum, 0.0), 1.0)
        k = 1 + int(round(ratio * (self.config.max_top_k - 1)))
        return max(1, min(k, self.config.max_top_k, probs.size(-1)))


def _stat_vector(stats: dict[int, ExpertRuntimeStats], n: int, attr: str, device: torch.device) -> torch.Tensor:
    values = [getattr(stats[index], attr) if index in stats else 1.0 for index in range(n)]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _metrics(probs: torch.Tensor, indices: torch.Tensor, k: int) -> dict[str, float]:
    flat = probs.reshape(-1, probs.size(-1))
    entropy = float((-(flat * torch.log(flat + 1e-9)).sum(dim=-1)).mean().item())
    distribution = torch.bincount(indices.flatten(), minlength=flat.size(-1)).float()
    distribution = distribution / (distribution.sum() + 1e-9)
    uniform = 1.0 / flat.size(-1)
    imbalance = float((distribution - uniform).abs().mean().item() / (uniform + 1e-9))
    confidence = float(torch.gather(flat, 1, indices).sum(dim=-1).mean().item())
    active = int((distribution > 0).sum().item())
    return {
        "router_entropy": round(entropy, 6),
        "routing_confidence": round(confidence, 6),
        "load_imbalance": round(imbalance, 6),
        "active_experts": float(active),
        "top_k": float(k),
    }


class RoutingHealthMonitor:
    """Detect routing collapse, saturation and under-utilization over a window."""

    def __init__(
        self,
        num_experts: int,
        window: int = 64,
        min_utilization: float = 0.05,
        max_saturation: float = 0.95,
    ) -> None:
        self.num_experts = num_experts
        self.window = window
        self.min_utilization = min_utilization
        self.max_saturation = max_saturation
        self._counts: deque[torch.Tensor] = deque(maxlen=window)
        self._entropies: deque[float] = deque(maxlen=window)

    def record(self, indices: torch.Tensor, entropy: float | None = None) -> None:
        counts = torch.bincount(indices.flatten().cpu(), minlength=self.num_experts).float()
        self._counts.append(counts)
        if entropy is not None:
            self._entropies.append(float(entropy))

    def utilization(self) -> torch.Tensor:
        if not self._counts:
            return torch.full((self.num_experts,), 1.0 / self.num_experts)
        totals = torch.stack(list(self._counts)).sum(dim=0)
        return totals / (totals.sum() + 1e-9)

    def health(self) -> dict[str, Any]:
        utilization = self.utilization()
        issues: list[str] = []
        maximum = float(utilization.max().item()) if utilization.numel() else 0.0
        minimum = float(utilization.min().item()) if utilization.numel() else 0.0
        if maximum > self.max_saturation:
            issues.append("expert_saturation")
        if minimum < self.min_utilization:
            issues.append("expert_underutilization")
        entropy = (
            float(sum(self._entropies) / len(self._entropies)) if self._entropies else None
        )
        if entropy is not None and self.num_experts > 1:
            if entropy < 0.25 * math.log(self.num_experts):
                issues.append("routing_collapse")
        return {
            "issues": issues,
            "healthy": not issues,
            "fallback_recommended": "routing_collapse" in issues or "expert_saturation" in issues,
            "max_share": round(maximum, 6),
            "min_share": round(minimum, 6),
            "mean_entropy": None if entropy is None else round(entropy, 6),
            "samples": len(self._counts),
            "utilization": [round(float(value), 6) for value in utilization.tolist()],
        }

    def fallback_route(self, logits: torch.Tensor) -> RoutingDecision:
        """Uniform-over-top-k fallback used only when health says collapse."""
        probs = F.softmax(logits.float(), dim=-1).reshape(-1, logits.size(-1))
        k = min(2, probs.size(-1))
        _, indices = torch.topk(probs, k=k, dim=-1)
        weights = torch.full(
            (probs.size(0), k), 1.0 / k, dtype=probs.dtype, device=probs.device
        )
        metrics = _metrics(probs, indices, k)
        metrics["fallback"] = 1.0
        return RoutingDecision(weights, indices, k, "fallback_top_k_uniform", metrics)


def build_strategy(name: str, config: RoutingConfig | None = None) -> BaseStrategy:
    config = config or RoutingConfig()
    strategies: dict[str, BaseStrategy] = {
        "top_k": TopKStrategy(config.top_k),
        "hierarchical": HierarchicalStrategy(config.top_k),
        "load_aware": LoadAwareStrategy(config.top_k),
        "confidence_aware": ConfidenceAwareStrategy(config.confidence_threshold, config.max_top_k),
        "domain_aware": DomainAwareStrategy(config.top_k),
        "adaptive": MultiObjectiveStrategy(config),
    }
    try:
        return strategies[name]
    except KeyError as exc:
        raise ValueError(f"Unknown routing strategy {name!r}; known={sorted(strategies)}") from exc


class RoutingPolicyComparator:
    """Compare strategies on identical logits with explicit metric records."""

    def compare(
        self,
        logits: torch.Tensor,
        context: dict[str, Any] | None = None,
        names: list[str] | None = None,
    ) -> dict[str, dict[str, float]]:
        names = names or [
            "top_k",
            "hierarchical",
            "load_aware",
            "confidence_aware",
            "adaptive",
        ]
        results: dict[str, dict[str, float]] = {}
        for name in names:
            decision = build_strategy(name).route(logits, context=context)
            results[name] = decision.metrics
        return results
