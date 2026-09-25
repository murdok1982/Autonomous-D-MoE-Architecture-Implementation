"""
PAQUETE: dynamic_moe_system
Arquitectura D-MoE Autónoma de Ciclo Cerrado
"""

from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon
from dynamic_moe_system.router_calibrator import DynamicRouterLoss, apply_confidence_gate
from dynamic_moe_system.moe_consolidator import MoEConsolidator
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient, SyntheticTrainingPair, TeacherDistillationResponse
from dynamic_moe_system.telemetry_and_buffer import NoveltyDetector, ExperienceBuffer, BufferDataset
from dynamic_moe_system.autonomous_trainer import AutonomousTrainer
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem

__all__ = [
    "DynamicMoESurgeon",
    "DynamicRouterLoss",
    "apply_confidence_gate",
    "MoEConsolidator",
    "FrontierTeacherClient",
    "SyntheticTrainingPair",
    "TeacherDistillationResponse",
    "NoveltyDetector",
    "ExperienceBuffer",
    "BufferDataset",
    "AutonomousTrainer",
    "SelfEvolvingMoESystem",
]
