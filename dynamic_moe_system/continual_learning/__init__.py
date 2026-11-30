"""Continual-learning facade: EWC, replay, distillation, LwF, projection."""

from dynamic_moe_system.continual_learning.engine import (
    ContinualBatch,
    ContinualLearningEngine,
    DriftDetector,
    TaskBoundary,
    TaskBoundaryDetector,
    project_gradients,
)
from dynamic_moe_system.continual_learning.ewc import ElasticWeightConsolidation, EWCState
from dynamic_moe_system.continual_learning.forgetting import (
    ForgettingEvaluator,
    ForgettingReport,
    distillation_loss,
)
from dynamic_moe_system.continual_learning.replay import ReplayBuffer, ReplaySample

__all__ = [
    "ContinualBatch",
    "ContinualLearningEngine",
    "DriftDetector",
    "EWCState",
    "ElasticWeightConsolidation",
    "ForgettingEvaluator",
    "ForgettingReport",
    "ReplayBuffer",
    "ReplaySample",
    "TaskBoundary",
    "TaskBoundaryDetector",
    "distillation_loss",
    "project_gradients",
]
