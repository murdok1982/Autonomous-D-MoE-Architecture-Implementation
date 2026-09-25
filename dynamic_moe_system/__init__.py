"""
Autonomous Closed-Loop Dynamic Mixture of Experts (D-MoE) System
"""

from dynamic_moe_system.adapters import (
    MoEAdapter,
    ModularMoEAdapter,
    FusedTensorMoEAdapter,
    Qwen2MoeAdapter,
    MixtralAdapter,
    get_moe_adapter,
)
from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon, DynamicRouterGate
from dynamic_moe_system.router_calibrator import (
    DynamicRouterLoss,
    apply_confidence_gate,
    compute_router_metrics,
)
from dynamic_moe_system.moe_consolidator import MoEConsolidator
from dynamic_moe_system.teacher_distiller import (
    FrontierTeacherClient,
    StructuredTrainingPair,
    TeacherDistillationResponse,
    QualityFilter,
)
from dynamic_moe_system.telemetry_and_buffer import (
    ExperienceBuffer,
    ExperienceRecord,
    BufferDataset,
    NoveltyDetector,
)
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem
from dynamic_moe_system.config import MoESystemConfig
from dynamic_moe_system.hardware import detect_hardware, HardwareProfile
from dynamic_moe_system.telemetry import TelemetryLogger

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
    "detect_hardware",
    "HardwareProfile",
    "TelemetryLogger",
]
