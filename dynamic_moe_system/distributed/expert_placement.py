"""Expert placement planning for expert-parallel deployments.

The planner produces an auditable assignment.  It does not claim that experts
were executed on multiple devices; execution requires a backend such as vLLM or
a custom expert-parallel runtime.  Placement is a prerequisite, not evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExpertPlacement:
    expert_id: str
    rank: int
    replicas: list[int] = field(default_factory=list)
    load: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "expert_id": self.expert_id,
            "rank": self.rank,
            "replicas": list(self.replicas),
            "load": self.load,
        }


@dataclass
class PlacementPlan:
    world_size: int
    placements: list[ExpertPlacement]
    balance_score: float
    replication_factor: int
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_size": self.world_size,
            "placements": [placement.to_dict() for placement in self.placements],
            "balance_score": self.balance_score,
            "replication_factor": self.replication_factor,
            "warnings": list(self.warnings),
            "scope": "PLANNED_NOT_EXECUTED",
        }


class ExpertPlacementPlanner:
    def __init__(self, world_size: int, replication_factor: int = 1) -> None:
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        if replication_factor < 1:
            raise ValueError("replication_factor must be >= 1")
        if replication_factor > world_size:
            raise ValueError("replication_factor cannot exceed world_size")
        self.world_size = world_size
        self.replication_factor = replication_factor

    def plan(
        self,
        expert_loads: dict[str, float],
        pinned: dict[str, int] | None = None,
    ) -> PlacementPlan:
        pinned = pinned or {}
        if not expert_loads:
            raise ValueError("expert_loads cannot be empty")
        rank_loads = [0.0] * self.world_size
        placements: list[ExpertPlacement] = []
        # Most-loaded experts first to improve balance.
        for expert_id, load in sorted(expert_loads.items(), key=lambda item: item[1], reverse=True):
            if load < 0:
                raise ValueError(f"Negative load for {expert_id}")
            primary = pinned.get(expert_id)
            if primary is None:
                primary = min(
                    range(self.world_size),
                    key=lambda rank: (rank_loads[rank], rank),
                )
            rank_loads[primary] += load
            replicas = []
            remaining = [rank for rank in range(self.world_size) if rank != primary]
            remaining.sort(key=lambda rank: rank_loads[rank])
            for rank in remaining[: self.replication_factor - 1]:
                rank_loads[rank] += load
                replicas.append(rank)
            placements.append(ExpertPlacement(expert_id, primary, replicas, load))
        mean = sum(rank_loads) / self.world_size
        maximum = max(rank_loads) if rank_loads else 0.0
        balance = 1.0 - (maximum - mean) / (maximum + 1e-9) if maximum > 0 else 1.0
        warnings = []
        if self.world_size > 1 and len(expert_loads) < self.world_size:
            warnings.append("fewer_experts_than_ranks")
        return PlacementPlan(
            world_size=self.world_size,
            placements=placements,
            balance_score=round(balance, 6),
            replication_factor=self.replication_factor,
            warnings=warnings,
        )
