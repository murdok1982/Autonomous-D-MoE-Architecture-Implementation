"""D-MoE 3.0 — Autonomous Dynamic Mixture of Experts research platform.

Key layers: expert genomes, evolution engine, continual learning, adaptive
routing, zero-downtime runtime, memory hierarchy, security/provenance,
observability and optional distributed prerequisites.
"""

from dynamic_moe_system.adapters import (
    FusedTensorMoEAdapter,
    MixtralAdapter,
    ModularMoEAdapter,
    MoEAdapter,
    Qwen2MoeAdapter,
    get_moe_adapter,
)
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.config import MoESystemConfig
from dynamic_moe_system.continual_learning import ContinualLearningEngine
from dynamic_moe_system.core import EventBus, PromotionEvidence, PromotionPolicy
from dynamic_moe_system.evolution import EvolutionEngine
from dynamic_moe_system.expert_genome import ExpertGenome, ExpertGenomeManager, GenomeRegistry
from dynamic_moe_system.hardware import HardwareProfile, detect_hardware
from dynamic_moe_system.moe_consolidator import MoEConsolidator
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem
from dynamic_moe_system.router_calibrator import (
    DynamicRouterLoss,
    apply_confidence_gate,
    compute_router_metrics,
)
from dynamic_moe_system.runtime import InferencePlane, ZeroDowntimeController
from dynamic_moe_system.teacher_distiller import (
    FrontierTeacherClient,
    QualityFilter,
    StructuredTrainingPair,
    TeacherDistillationResponse,
)
from dynamic_moe_system.telemetry import TelemetryLogger
from dynamic_moe_system.telemetry_and_buffer import (
    BufferDataset,
    ExperienceBuffer,
    ExperienceRecord,
    NoveltyDetector,
)
from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon, DynamicRouterGate

__all__ = [
    "MoEAdapter",
    "ModularMoEAdapter",
    "FusedTensorMoEAdapter",
    "Qwen2MoeAdapter",
    "MixtralAdapter",
    "get_moe_adapter",
    "DynamicMoESurgeon",
    "DynamicRouterGate",
    "DynamicRouterLoss",
    "apply_confidence_gate",
    "compute_router_metrics",
    "MoEConsolidator",
    "FrontierTeacherClient",
    "StructuredTrainingPair",
    "TeacherDistillationResponse",
    "QualityFilter",
    "ExperienceBuffer",
    "ExperienceRecord",
    "BufferDataset",
    "NoveltyDetector",
    "AutonomousTrainer",
    "SelfEvolvingMoESystem",
    "MoESystemConfig",
    "ContinualLearningEngine",
    "EventBus",
    "PromotionEvidence",
    "PromotionPolicy",
    "EvolutionEngine",
    "ExpertGenome",
    "ExpertGenomeManager",
    "GenomeRegistry",
    "InferencePlane",
    "ZeroDowntimeController",
    "detect_hardware",
    "HardwareProfile",
    "TelemetryLogger",
]
