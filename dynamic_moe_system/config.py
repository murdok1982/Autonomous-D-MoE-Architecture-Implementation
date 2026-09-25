"""
MÓDULO: dynamic_moe_system/config.py
DESCRIPCIÓN: Sistema centralizado de configuración con validación y tipado estricto.
"""

from dataclasses import dataclass, field, asdict
from typing import Dict, Any, Optional
import os
import json


@dataclass
class ModelConfig:
    name: str = "mock_moe"
    device: Optional[str] = None
    dtype: str = "auto"
    hidden_dim: int = 64
    num_experts: int = 4
    num_experts_per_tok: int = 2
    max_allowed_experts: int = 8
    vocab_size: int = 256


@dataclass
class TrainingConfig:
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    num_epochs: int = 3
    batch_size: int = 2
    gradient_clip: float = 1.0
    regression_threshold: float = 0.20  # Rollback si la pérdida de validación empeora más del 20%
    patience: int = 2
    checkpoints_dir: str = "./checkpoints"


@dataclass
class RoutingConfig:
    tau: float = 0.85
    lambda_target: float = 0.5
    lambda_norm: float = 0.1
    delta_threshold: float = 0.25
    confidence_threshold: float = 0.65
    entropy_threshold: float = 2.0


@dataclass
class NoveltyConfig:
    perplexity_threshold: float = 35.0
    router_entropy_threshold: float = 2.0
    confidence_threshold: float = 0.65
    weight_perplexity: float = 0.35
    weight_entropy: float = 0.35
    weight_confidence: float = 0.30


@dataclass
class UtilityConfig:
    weight_activation: float = 0.30
    weight_loss_reduction: float = 0.25
    weight_specialization: float = 0.20
    weight_validation_gain: float = 0.15
    weight_redundancy: float = 0.05
    weight_resource_cost: float = 0.05
    prune_threshold: float = 0.05
    cosine_merge_threshold: float = 0.85


@dataclass
class TeacherConfig:
    provider: str = "synthetic"  # "openai", "anthropic", "synthetic"
    model: str = "gpt-4o"
    timeout: float = 30.0
    mock_mode: bool = True
    min_quality_score: float = 0.70


@dataclass
class BufferConfig:
    file_path: str = "./experience_buffer.jsonl"
    threshold: int = 10
    max_samples: int = 1000
    deduplication: bool = True


@dataclass
class TelemetryConfig:
    enabled: bool = True
    log_dir: str = "./logs"
    json_log_file: str = "./logs/telemetry.jsonl"


@dataclass
class MoESystemConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    novelty: NoveltyConfig = field(default_factory=NoveltyConfig)
    utility: UtilityConfig = field(default_factory=UtilityConfig)
    teacher: TeacherConfig = field(default_factory=TeacherConfig)
    buffer: BufferConfig = field(default_factory=BufferConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MoESystemConfig":
        model_cfg = ModelConfig(**data.get("model", {}))
        training_cfg = TrainingConfig(**data.get("training", {}))
        routing_cfg = RoutingConfig(**data.get("routing", {}))
        novelty_cfg = NoveltyConfig(**data.get("novelty", {}))
        utility_cfg = UtilityConfig(**data.get("utility", {}))
        teacher_cfg = TeacherConfig(**data.get("teacher", {}))
        buffer_cfg = BufferConfig(**data.get("buffer", {}))
        telemetry_cfg = TelemetryConfig(**data.get("telemetry", {}))
        return cls(
            model=model_cfg,
            training=training_cfg,
            routing=routing_cfg,
            novelty=novelty_cfg,
            utility=utility_cfg,
            teacher=teacher_cfg,
            buffer=buffer_cfg,
            telemetry=telemetry_cfg,
        )

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @classmethod
    def load_json(cls, path: str) -> "MoESystemConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
