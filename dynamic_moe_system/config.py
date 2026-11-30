"""Central configuration with explicit modes and validated dataclasses."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any


@dataclass
class ModelConfig:
    name: str = "mock_moe"
    mode: str = "synthetic"  # synthetic | real_model
    model_id: str = "synthetic://mock_moe"
    checkpoint_path: str | None = None
    device: str | None = None
    dtype: str = "auto"
    hidden_dim: int = 64
    num_experts: int = 4
    num_experts_per_tok: int = 2
    max_allowed_experts: int = 8
    vocab_size: int = 256
    max_length: int = 512
    local_files_only: bool = True
    trust_remote_code: bool = False


@dataclass
class TrainingConfig:
    learning_rate: float = 2e-4
    weight_decay: float = 0.01
    num_epochs: int = 3
    batch_size: int = 2
    gradient_clip: float = 1.0
    regression_threshold: float = 0.20
    patience: int = 2
    checkpoints_dir: str = "./checkpoints"
    gradient_accumulation_steps: int = 1
    use_mixed_precision: bool = False
    gradient_checkpointing: bool = False


@dataclass
class RoutingConfig:
    tau: float = 0.85
    lambda_target: float = 0.5
    lambda_norm: float = 0.1
    delta_threshold: float = 0.25
    confidence_threshold: float = 0.65
    entropy_threshold: float = 2.0
    top_k: int = 2
    max_top_k: int = 4
    dynamic_top_k: bool = True
    load_balance_strength: float = 0.1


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
    provider: str = "mock"  # mock | production
    model: str = "gpt-4o"
    timeout: float = 30.0
    max_retries: int = 2
    requests_per_minute: int = 60
    mock_mode: bool = True
    min_quality_score: float = 0.70
    allow_mock_in_production: bool = False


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
class NeurogenesisConfig:
    create_threshold: float = 0.70
    retire_threshold: float = 0.45
    patience: int = 2
    min_evidence: int = 2
    max_experts: int = 8
    max_experts_total: int = 24


@dataclass
class ContinualConfig:
    ewc_lambda: float = 0.4
    fisher_samples: int = 16
    replay_capacity: int = 512
    replay_ratio: float = 0.3
    distillation_temperature: float = 2.0
    distillation_alpha: float = 0.5
    forgetting_tolerance: float = 0.05


@dataclass
class LifecycleConfig:
    state_file: str = "./checkpoints/expert_registry.json"
    expert_checkpoint_dir: str = "./checkpoints/experts"
    max_retired: int = 16


@dataclass
class ExecutionConfig:
    max_batch_size: int = 8
    min_batch_size: int = 1
    target_ram_pct: float = 80.0
    target_vram_pct: float = 85.0
    prefer_mixed_precision: bool = True
    enable_gradient_checkpointing: bool = True


@dataclass
class SecurityConfig:
    allowed_checkpoint_roots: list = field(default_factory=lambda: ["./checkpoints"])
    prefer_safetensors: bool = True
    allow_remote_code: bool = False


@dataclass
class ValidationConfig:
    require_checkpoint_verification: bool = True
    min_seeds_for_benchmark: int = 3
    require_security_clean: bool = True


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
    neurogenesis: NeurogenesisConfig = field(default_factory=NeurogenesisConfig)
    continual: ContinualConfig = field(default_factory=ContinualConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    security: SecurityConfig = field(default_factory=SecurityConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoESystemConfig:
        nested = {
            "model": ModelConfig,
            "training": TrainingConfig,
            "routing": RoutingConfig,
            "novelty": NoveltyConfig,
            "utility": UtilityConfig,
            "teacher": TeacherConfig,
            "buffer": BufferConfig,
            "telemetry": TelemetryConfig,
            "neurogenesis": NeurogenesisConfig,
            "continual": ContinualConfig,
            "lifecycle": LifecycleConfig,
            "execution": ExecutionConfig,
            "security": SecurityConfig,
            "validation": ValidationConfig,
        }
        kwargs: dict[str, Any] = {}
        for key, klass in nested.items():
            payload = data.get(key, {})
            allowed = {f.name for f in fields(klass)}
            kwargs[key] = klass(**{k: v for k, v in payload.items() if k in allowed})
        return cls(**kwargs)

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)

    @classmethod
    def load_json(cls, path: str) -> MoESystemConfig:
        with open(path, encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))
