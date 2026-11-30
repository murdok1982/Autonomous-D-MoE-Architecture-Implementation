"""Dynamic expert evolution: split, mutate, prune, consolidate, meta-learn."""

from dynamic_moe_system.evolution.access import (
    copy_expert,
    expert_relative_norm,
    iter_all_layers,
    restore_expert,
    snapshot_expert,
)
from dynamic_moe_system.evolution.engine import EvolutionCycleReport, EvolutionEngine
from dynamic_moe_system.evolution.meta import EvolutionStrategy, MetaLearner, StrategyStats
from dynamic_moe_system.evolution.mutate import ExpertMutator, MutationError, MutationResult
from dynamic_moe_system.evolution.prune import (
    ExpertPruner,
    ExpertUtilityEvidence,
    ExpertUtilityScorer,
    PruneDecision,
    PruneResult,
    QuarantineManager,
    UtilityScore,
)
from dynamic_moe_system.evolution.split import ExpertSplitter, SplitAnalysis, SplitResult

__all__ = [
    "EvolutionCycleReport",
    "EvolutionEngine",
    "EvolutionStrategy",
    "ExpertMutator",
    "ExpertPruner",
    "ExpertSplitter",
    "ExpertUtilityEvidence",
    "ExpertUtilityScorer",
    "MetaLearner",
    "MutationError",
    "MutationResult",
    "PruneDecision",
    "PruneResult",
    "QuarantineManager",
    "SplitAnalysis",
    "SplitResult",
    "StrategyStats",
    "UtilityScore",
    "copy_expert",
    "expert_relative_norm",
    "iter_all_layers",
    "restore_expert",
    "snapshot_expert",
]
