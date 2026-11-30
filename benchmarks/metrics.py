"""Metric helpers: statistics and benchmark aggregation."""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class StatisticalSummary:
    n: int
    mean: float
    std: float
    ci95_low: float
    ci95_high: float
    values: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return payload


def summarize(values: Iterable[float], confidence: float = 0.95) -> StatisticalSummary:
    data = [float(value) for value in values]
    if not data:
        raise ValueError("Cannot summarize an empty sequence")
    n = len(data)
    mean = statistics.fmean(data)
    std = statistics.stdev(data) if n > 1 else 0.0
    if n > 1:
        # Normal approximation; documented instead of pretending to be exact t.
        z = 1.96 if abs(confidence - 0.95) < 1e-9 else 2.576
        margin = z * std / math.sqrt(n)
    else:
        margin = 0.0
    return StatisticalSummary(
        n=n,
        mean=mean,
        std=std,
        ci95_low=mean - margin,
        ci95_high=mean + margin,
        values=data,
    )


def paired_delta(before: list[float], after: list[float]) -> StatisticalSummary:
    if len(before) != len(after):
        raise ValueError("Paired comparisons require equal-length sequences")
    return summarize([b - a for a, b in zip(before, after, strict=False)])


def quality_metrics(evaluation: dict[str, Any]) -> dict[str, float]:
    return {
        "validation_loss": float(evaluation["avg_loss"]),
        "perplexity": float(evaluation["perplexity"]),
        "target_tokens": float(evaluation.get("num_target_tokens", 0)),
        "skipped_samples": float(evaluation.get("num_skipped", 0)),
    }


def moe_metrics(evaluation: dict[str, Any]) -> dict[str, float]:
    return {
        "router_entropy": float(evaluation.get("router_entropy", 0.0)),
        "routing_confidence": float(evaluation.get("routing_confidence", 0.0)),
        "expert_utilization_pct": float(evaluation.get("expert_utilization_pct", 0.0)),
        "load_imbalance_cv": float(evaluation.get("load_imbalance_cv", 0.0)),
        "num_experts": float(evaluation.get("num_experts", 0)),
    }


def performance_metrics(evaluation: dict[str, Any]) -> dict[str, float]:
    return {
        "tokens_per_sec": float(evaluation.get("tokens_per_sec", 0.0)),
        "avg_latency_ms": float(evaluation.get("avg_latency_ms", 0.0)),
        "ram_usage_pct": float(evaluation.get("ram_usage_pct", 0.0)),
        "vram_allocated_mb": float(evaluation.get("vram_allocated_mb", 0.0)),
    }


def continual_metrics(forgetting_report: dict[str, Any] | None) -> dict[str, float]:
    if not forgetting_report:
        return {}
    return {
        "forgetting": float(forgetting_report.get("forgetting", 0.0)),
        "backward_transfer": float(forgetting_report.get("backward_transfer", 0.0)),
        "forward_transfer": float(forgetting_report.get("forward_transfer") or 0.0),
    }
