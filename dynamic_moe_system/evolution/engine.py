"""Evolution engine: evidence-gated operations plus meta-learning selection."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.config import EvolutionConfig
from dynamic_moe_system.core.events import EventBus
from dynamic_moe_system.evolution.meta import EvolutionStrategy, MetaLearner
from dynamic_moe_system.evolution.mutate import ExpertMutator, MutationResult
from dynamic_moe_system.evolution.prune import ExpertPruner, PruneDecision, PruneResult, QuarantineManager
from dynamic_moe_system.evolution.split import ExpertSplitter, SplitResult
from dynamic_moe_system.expert_genome.manager import ExpertGenomeManager


@dataclass
class EvolutionCycleReport:
    strategy: str
    accepted: bool
    quality_before: float | None
    quality_after: float | None
    reward: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "accepted": self.accepted,
            "quality_before": self.quality_before,
            "quality_after": self.quality_after,
            "reward": self.reward,
            "details": dict(self.details),
        }


class EvolutionEngine:
    """Coordinates split/mutate/prune and records strategy outcomes.

    It never promotes a model.  It returns evidence; promotion is owned by the
    control plane and its policies.
    """

    def __init__(
        self,
        adapter: MoEAdapter,
        config: EvolutionConfig | None = None,
        manager: ExpertGenomeManager | None = None,
        events: EventBus | None = None,
        state_dir: str = "./checkpoints/evolution",
    ) -> None:
        self.adapter = adapter
        self.config = config or EvolutionConfig()
        self.manager = manager
        self.events = events
        os.makedirs(state_dir, exist_ok=True)
        self.meta = MetaLearner(
            os.path.join(state_dir, "meta_learner.json"),
            strategy=self.config.strategy_selector,
            exploration_alpha=self.config.exploration_alpha,
        )
        self.mutator = ExpertMutator(
            adapter, events=events, max_relative_delta=self.config.mutation_max_relative_delta
        )
        self.splitter = ExpertSplitter(adapter, manager=manager, events=events)
        self.pruner = ExpertPruner(
            adapter,
            quarantine=QuarantineManager(
                os.path.join(state_dir, "quarantine.json"),
                required_cycles=self.config.prune_quarantine_cycles,
            ),
            manager=manager,
            events=events,
        )

    # Meta -----------------------------------------------------------------
    def select_strategy(self, seed: int | None = None) -> str:
        return self.meta.select(
            available=[strategy.value for strategy in EvolutionStrategy], seed=seed
        )

    @staticmethod
    def composite_reward(
        quality_before: float,
        quality_after: float,
        cost: float = 0.0,
        regression_tolerance: float = 0.0,
        throughput_gain: float = 0.0,
    ) -> float:
        """Quality-first reward; throughput cannot compensate a quality loss.

        ``quality`` is a score where higher is better.  A regression below
        ``-regression_tolerance`` is heavily penalised.
        """
        delta = quality_after - quality_before
        if delta < -regression_tolerance:
            return -10.0 + delta
        return delta - 0.1 * max(cost, 0.0) + 0.01 * min(throughput_gain, 1.0)

    def record(self, strategy: str, reward: float, metrics: dict[str, Any] | None = None) -> None:
        self.meta.record(strategy, reward, metadata=metrics)

    # Operations -----------------------------------------------------------
    def mutate(
        self,
        expert_id: str,
        expert_idx: int,
        kind: str = "noise",
        strength: float = 0.01,
        fraction: float = 0.01,
        seed: int | None = None,
    ) -> MutationResult:
        result = self.mutator.mutate(
            expert_id, expert_idx, kind=kind, strength=strength, fraction=fraction, seed=seed
        )
        if self.manager is not None and result.applied:
            self.manager.refresh_artifact(expert_id, self.adapter, expert_idx, reason=f"mutation:{kind}")
        if self.manager is not None:
            _, record = self.manager.record_mutation(
                expert_id,
                kind=kind,
                reason="evolution_cycle",
                parameters={"strength": strength, "fraction": fraction, "seed": seed},
                cost={"seconds": result.cost_seconds},
                result="applied" if result.applied else "rejected",
            )
            result.mutation_id = record.mutation_id
        return result

    def revert_mutation(self, mutation_id: str, expert_id: str, expert_idx: int) -> int:
        restored = self.mutator.revert(mutation_id, expert_idx)
        if self.manager is not None:
            self.manager.refresh_artifact(expert_id, self.adapter, expert_idx, reason="mutation_reverted")
            self.manager.mark_mutation_reverted(expert_id, mutation_id)
        return restored

    def split(self, *args: Any, **kwargs: Any) -> SplitResult:
        return self.splitter.split(*args, **kwargs)

    def decide_prune(self, evidence: Any) -> PruneDecision:
        return self.pruner.decide(evidence)

    def prune(self, expert_id: str, expert_index: int, decision: PruneDecision) -> PruneResult:
        return self.pruner.prune(expert_id, expert_index, decision=decision)

    def restore(self, archived_expert_id: str, domain: str = "restored") -> dict[str, Any]:
        return self.pruner.restore(archived_expert_id, domain=domain)

    def snapshot(self) -> dict[str, Any]:
        return {
            "strategy_selector": self.meta.snapshot(),
            "config": self.config.model_dump(mode="json"),
        }
