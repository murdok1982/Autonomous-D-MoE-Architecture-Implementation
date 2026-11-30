"""Validated expert consolidation with rollback."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.moe_consolidator import MoEConsolidator


@dataclass
class ConsolidationResult:
    merged: bool
    layer_idx: int
    idx_a: int
    idx_b: int
    before_metric: float | None = None
    after_metric: float | None = None
    rolled_back: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _expert_vector(block: nn.Module, index: int) -> torch.Tensor:
    experts = block.experts
    tensors: list[torch.Tensor] = []
    if isinstance(experts, nn.ModuleList):
        tensors = [parameter.detach().reshape(-1) for parameter in experts[index].parameters()]
    elif hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
        tensors = [
            experts.gate_up_proj.detach()[index].reshape(-1),
            experts.down_proj.detach()[index].reshape(-1),
        ]
    else:
        raise TypeError("Unsupported expert container")
    return torch.cat(tensors)


def expert_cosine_similarity(adapter: MoEAdapter, layer_idx: int, idx_a: int, idx_b: int) -> float:
    block = adapter.get_all_moe_blocks()[layer_idx][1]
    a = _expert_vector(block, idx_a)
    b = _expert_vector(block, idx_b)
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


class ConsolidationEngine:
    """Merge experts, measure the effect and keep the change only if safe."""

    def __init__(self, adapter: MoEAdapter, merge_threshold: float = 0.85) -> None:
        self.adapter = adapter
        self.merge_threshold = merge_threshold

    def find_redundant(
        self, layer_idx: int, min_similarity: float | None = None
    ) -> list[tuple[int, int, float]]:
        threshold = self.merge_threshold if min_similarity is None else min_similarity
        num_experts = self.adapter.get_num_experts(layer_idx)
        pairs: list[tuple[int, int, float]] = []
        for idx_a in range(2, num_experts):
            for idx_b in range(idx_a + 1, num_experts):
                similarity = expert_cosine_similarity(self.adapter, layer_idx, idx_a, idx_b)
                if similarity >= threshold:
                    pairs.append((idx_a, idx_b, similarity))
        return sorted(pairs, key=lambda item: item[2], reverse=True)

    def merge_with_validation(
        self,
        layer_idx: int,
        idx_a: int,
        idx_b: int,
        evaluator: Callable[[], float],
        alpha: float = 0.5,
        tolerance: float = 0.02,
        all_layers: bool = True,
    ) -> ConsolidationResult:
        snapshot = self.adapter._snapshot()
        before = float(evaluator())
        consolidator = MoEConsolidator(self.adapter.model)
        layer_indices = (
            list(range(len(self.adapter.get_all_moe_blocks()))) if all_layers else [layer_idx]
        )
        try:
            for target_layer in layer_indices:
                consolidator.merge_two_experts(target_layer, idx_a, idx_b, alpha=alpha)
        except Exception as exc:  # noqa: BLE001
            self.adapter._rollback(snapshot)
            return ConsolidationResult(
                merged=False,
                layer_idx=layer_idx,
                idx_a=idx_a,
                idx_b=idx_b,
                before_metric=before,
                rolled_back=True,
                reason=f"merge_failed: {exc}",
            )

        after = float(evaluator())
        allowed = before * (1.0 + tolerance) if before >= 0 else before + abs(before) * tolerance + tolerance
        if after > allowed:
            self.adapter._rollback(snapshot)
            return ConsolidationResult(
                merged=False,
                layer_idx=layer_idx,
                idx_a=idx_a,
                idx_b=idx_b,
                before_metric=before,
                after_metric=after,
                rolled_back=True,
                reason=f"quality_regression ({after:.6f} > {allowed:.6f})",
            )
        return ConsolidationResult(
            merged=True,
            layer_idx=layer_idx,
            idx_a=idx_a,
            idx_b=idx_b,
            before_metric=before,
            after_metric=after,
            reason="validated",
        )
