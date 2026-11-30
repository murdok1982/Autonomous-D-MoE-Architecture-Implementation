"""Strict, versioned configuration for D-MoE 3.0.

Configuration is validated with Pydantic v2.  Unknown keys are rejected instead
of being silently dropped, values are range-checked, cross-field invariants are
enforced and legacy schemas are migrated explicitly.  The public API
(``load_json`` / ``save_json`` / ``from_dict`` / ``to_dict``) is preserved for
backwards compatibility with D-MoE 2.0 call sites.
"""

from __future__ import annotations

import json
import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

CONFIG_SCHEMA_VERSION = 3
SUPPORTED_SCHEMA_VERSIONS = (1, 2, 3)


class ConfigError(ValueError):
    """Raised when a configuration document cannot be validated or migrated."""


class _StrictModel(BaseModel):
    """Base model: reject unknown keys and validate on assignment."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ModelConfig(_StrictModel):
    name: str = Field(default="mock_moe", min_length=1)
    mode: Literal["synthetic", "real_model"] = "synthetic"
    model_id: str = Field(default="synthetic://mock_moe", min_length=1)
    checkpoint_path: str | None = None
    device: str | None = None
    dtype: str = "auto"
    hidden_dim: int = Field(default=64, ge=8, le=65536)
    num_experts: int = Field(default=4, ge=1, le=1024)
    num_experts_per_tok: int = Field(default=2, ge=1, le=64)
    max_allowed_experts: int = Field(default=8, ge=1, le=4096)
    vocab_size: int = Field(default=256, ge=8, le=2_000_000)
    max_length: int = Field(default=512, ge=8, le=1_000_000)
    local_files_only: bool = True
    trust_remote_code: bool = False

    @model_validator(mode="after")
    def _check_experts(self) -> ModelConfig:
        if self.num_experts_per_tok > self.num_experts:
            raise ValueError("num_experts_per_tok cannot exceed num_experts")
        if self.max_allowed_experts < self.num_experts:
            raise ValueError("max_allowed_experts cannot be smaller than num_experts")
        if self.mode == "real_model" and not self.checkpoint_path:
            # Loading validates the path; the config itself only states intent.
            pass
        return self


class TrainingConfig(_StrictModel):
    learning_rate: float = Field(default=2e-4, gt=0.0, le=1.0)
    weight_decay: float = Field(default=0.01, ge=0.0, le=1.0)
    num_epochs: int = Field(default=3, ge=1, le=1000)
    batch_size: int = Field(default=2, ge=1, le=4096)
    gradient_clip: float = Field(default=1.0, gt=0.0, le=1000.0)
    regression_threshold: float = Field(default=0.20, ge=0.0, le=10.0)
    patience: int = Field(default=2, ge=1, le=100)
    checkpoints_dir: str = "./checkpoints"
    gradient_accumulation_steps: int = Field(default=1, ge=1, le=1024)
    use_mixed_precision: bool = False
    gradient_checkpointing: bool = False
    # When True, training is blocked without an independent validation dataset.
    # When False, training may proceed but the result is explicitly marked as
    # unverified; training samples are never reused as validation.
    require_validation_dataset: bool = False
    leakage_check: bool = True


class RoutingConfig(_StrictModel):
    tau: float = Field(default=0.85, ge=0.0, le=1.0)
    lambda_target: float = Field(default=0.5, ge=0.0, le=100.0)
    lambda_norm: float = Field(default=0.1, ge=0.0, le=100.0)
    delta_threshold: float = Field(default=0.25, ge=0.0, le=10.0)
    confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    entropy_threshold: float = Field(default=2.0, ge=0.0, le=100.0)
    top_k: int = Field(default=2, ge=1, le=64)
    max_top_k: int = Field(default=4, ge=1, le=64)
    dynamic_top_k: bool = True
    load_balance_strength: float = Field(default=0.1, ge=0.0, le=10.0)
    strategy: Literal[
        "top_k", "hierarchical", "load_aware", "confidence_aware", "domain_aware", "adaptive"
    ] = "adaptive"
    health_min_utilization: float = Field(default=0.05, ge=0.0, le=1.0)
    health_max_saturation: float = Field(default=0.95, ge=0.0, le=1.0)
    # Multi-objective routing weights (calibrated experimentally; not universal).
    weight_quality: float = Field(default=1.0, ge=0.0, le=100.0)
    weight_latency: float = Field(default=0.1, ge=0.0, le=100.0)
    weight_cost: float = Field(default=0.1, ge=0.0, le=100.0)
    weight_uncertainty: float = Field(default=0.1, ge=0.0, le=100.0)
    weight_imbalance: float = Field(default=0.1, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def _check_k(self) -> RoutingConfig:
        if self.top_k > self.max_top_k:
            raise ValueError("top_k cannot exceed max_top_k")
        return self


class NoveltyConfig(_StrictModel):
    perplexity_threshold: float = Field(default=35.0, gt=0.0)
    router_entropy_threshold: float = Field(default=2.0, ge=0.0)
    confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    weight_perplexity: float = Field(default=0.35, ge=0.0, le=1.0)
    weight_entropy: float = Field(default=0.35, ge=0.0, le=1.0)
    weight_confidence: float = Field(default=0.30, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_weights(self) -> NoveltyConfig:
        total = self.weight_perplexity + self.weight_entropy + self.weight_confidence
        if total <= 0:
            raise ValueError("novelty weights must sum to a positive value")
        return self


class UtilityConfig(_StrictModel):
    weight_activation: float = Field(default=0.30, ge=0.0, le=1.0)
    weight_loss_reduction: float = Field(default=0.25, ge=0.0, le=1.0)
    weight_specialization: float = Field(default=0.20, ge=0.0, le=1.0)
    weight_validation_gain: float = Field(default=0.15, ge=0.0, le=1.0)
    weight_redundancy: float = Field(default=0.05, ge=0.0, le=1.0)
    weight_resource_cost: float = Field(default=0.05, ge=0.0, le=1.0)
    prune_threshold: float = Field(default=0.05, ge=0.0, le=1.0)
    cosine_merge_threshold: float = Field(default=0.85, ge=-1.0, le=1.0)


class TeacherConfig(_StrictModel):
    provider: Literal["mock", "production"] = "mock"
    model: str = "gpt-4o"
    timeout: float = Field(default=30.0, gt=0.0, le=600.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    requests_per_minute: int = Field(default=60, ge=1, le=100000)
    mock_mode: bool = True
    min_quality_score: float = Field(default=0.70, ge=0.0, le=1.0)
    allow_mock_in_production: bool = False


class BufferConfig(_StrictModel):
    file_path: str = "./experience_buffer.jsonl"
    threshold: int = Field(default=10, ge=1, le=1_000_000)
    max_samples: int = Field(default=1000, ge=1, le=10_000_000)
    deduplication: bool = True


class TelemetryConfig(_StrictModel):
    enabled: bool = True
    log_dir: str = "./logs"
    json_log_file: str = "./logs/telemetry.jsonl"


class NeurogenesisConfig(_StrictModel):
    create_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    retire_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    patience: int = Field(default=2, ge=1, le=100)
    min_evidence: int = Field(default=2, ge=1, le=10000)
    max_experts: int = Field(default=8, ge=1, le=4096)
    max_experts_total: int = Field(default=24, ge=1, le=65536)

    @model_validator(mode="after")
    def _check_thresholds(self) -> NeurogenesisConfig:
        if self.retire_threshold >= self.create_threshold:
            raise ValueError("retire_threshold must be lower than create_threshold")
        if self.max_experts_total < self.max_experts:
            raise ValueError("max_experts_total cannot be smaller than max_experts")
        return self


class ContinualConfig(_StrictModel):
    ewc_lambda: float = Field(default=0.4, ge=0.0, le=1e6)
    fisher_samples: int = Field(default=16, ge=1, le=100000)
    replay_capacity: int = Field(default=512, ge=1, le=10_000_000)
    replay_ratio: float = Field(default=0.3, ge=0.0, le=10.0)
    distillation_temperature: float = Field(default=2.0, gt=0.0, le=100.0)
    distillation_alpha: float = Field(default=0.5, ge=0.0, le=1.0)
    forgetting_tolerance: float = Field(default=0.05, ge=0.0, le=10.0)
    # Feature switches: each technique can be enabled, disabled and ablated.
    enable_ewc: bool = True
    enable_replay: bool = True
    enable_distillation: bool = True
    enable_lwf: bool = False
    enable_gradient_projection: bool = False
    online_ewc_decay: float = Field(default=0.9, ge=0.0, le=1.0)
    task_boundary_threshold: float = Field(default=0.3, ge=0.0, le=10.0)
    drift_threshold: float = Field(default=0.25, ge=0.0, le=10.0)
    gradient_projection_strength: float = Field(default=1.0, ge=0.0, le=10.0)


class LifecycleConfig(_StrictModel):
    state_file: str = "./checkpoints/expert_registry.json"
    expert_checkpoint_dir: str = "./checkpoints/experts"
    max_retired: int = Field(default=16, ge=1, le=100000)


class ExecutionConfig(_StrictModel):
    max_batch_size: int = Field(default=8, ge=1, le=100000)
    min_batch_size: int = Field(default=1, ge=1, le=100000)
    target_ram_pct: float = Field(default=80.0, gt=0.0, le=100.0)
    target_vram_pct: float = Field(default=85.0, gt=0.0, le=100.0)
    prefer_mixed_precision: bool = True
    enable_gradient_checkpointing: bool = True

    @model_validator(mode="after")
    def _check_batch(self) -> ExecutionConfig:
        if self.min_batch_size > self.max_batch_size:
            raise ValueError("min_batch_size cannot exceed max_batch_size")
        return self


class SecurityConfig(_StrictModel):
    allowed_checkpoint_roots: list[str] = Field(default_factory=lambda: ["./checkpoints"])
    prefer_safetensors: bool = True
    allow_remote_code: bool = False
    require_artifact_manifest: bool = True
    signature_algorithm: Literal["none", "ed25519"] = "none"
    # Explicit, audited opt-in for development-only unsigned artifacts.
    allow_unsigned_artifacts: bool = False


class ValidationConfig(_StrictModel):
    require_checkpoint_verification: bool = True
    min_seeds_for_benchmark: int = Field(default=3, ge=1, le=1000)
    require_security_clean: bool = True


class RuntimeConfig(_StrictModel):
    """Inference/evolution plane separation and promotion policy."""

    enabled: bool = True
    backend: Literal["torch_eager", "torch_compile", "cuda_graphs", "vllm"] = "torch_eager"
    shadow_mode: bool = True
    shadow_sample_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    drain_timeout_seconds: float = Field(default=30.0, gt=0.0, le=3600.0)
    max_retained_versions: int = Field(default=3, ge=1, le=100)
    min_quality_improvement: float = Field(default=0.0, ge=-1.0, le=1.0)
    max_acceptable_regression: float = Field(default=0.02, ge=0.0, le=1.0)
    require_shadow_before_promotion: bool = False
    allow_promotion_without_shadow: bool = True


class MemoryConfig(_StrictModel):
    l1_budget_mb: float = Field(default=512.0, gt=0.0)
    l2_budget_mb: float = Field(default=1024.0, gt=0.0)
    l3_dir: str = "./checkpoints/l3"
    eviction_policy: Literal["lru", "lfu", "hybrid"] = "hybrid"
    prefetch_popularity_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    pressure_high: float = Field(default=0.90, ge=0.0, le=1.0)
    pressure_low: float = Field(default=0.70, ge=0.0, le=1.0)
    async_loading: bool = True
    compress_checkpoints: bool = False

    @model_validator(mode="after")
    def _check_pressure(self) -> MemoryConfig:
        if self.pressure_low >= self.pressure_high:
            raise ValueError("pressure_low must be lower than pressure_high")
        return self


class GenomeConfig(_StrictModel):
    registry_path: str = "./checkpoints/genome_registry.json"
    artifacts_dir: str = "./checkpoints/experts"
    max_generations: int = Field(default=64, ge=1, le=100000)
    hash_algorithm: Literal["sha256"] = "sha256"


class EvolutionConfig(_StrictModel):
    enabled: bool = True
    min_evidence: int = Field(default=2, ge=1, le=100000)
    split_min_gain: float = Field(default=0.0, ge=-1.0, le=1.0)
    mutation_max_relative_delta: float = Field(default=0.1, ge=0.0, le=1.0)
    prune_quarantine_cycles: int = Field(default=2, ge=1, le=1000)
    max_operations_per_cycle: int = Field(default=2, ge=1, le=1000)
    strategy_selector: Literal["ucb", "epsilon_greedy", "greedy"] = "ucb"
    exploration_alpha: float = Field(default=0.5, ge=0.0, le=10.0)
    rollout_budget: int = Field(default=64, ge=1, le=1_000_000)


class ObservabilityConfig(_StrictModel):
    metrics_enabled: bool = True
    tracing_enabled: bool = True
    structured_logging: bool = True
    prometheus_namespace: str = "dmoe"
    snapshot_path: str = "./logs/system_snapshot.json"
    dashboard_enabled: bool = False
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = Field(default=8765, ge=1, le=65535)


class DistributedConfig(_StrictModel):
    enabled: bool = False
    backend: Literal["gloo", "nccl"] = "gloo"
    world_size: int = Field(default=1, ge=1, le=1024)
    master_addr: str = "127.0.0.1"
    master_port: int = Field(default=29500, ge=1, le=65535)
    shard_dir: str = "./checkpoints/shards"
    expert_parallel: bool = False
    replication_factor: int = Field(default=1, ge=1, le=128)


class MoESystemConfig(_StrictModel):
    schema_version: int = CONFIG_SCHEMA_VERSION
    model: ModelConfig = Field(default_factory=ModelConfig)
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    novelty: NoveltyConfig = Field(default_factory=NoveltyConfig)
    utility: UtilityConfig = Field(default_factory=UtilityConfig)
    teacher: TeacherConfig = Field(default_factory=TeacherConfig)
    buffer: BufferConfig = Field(default_factory=BufferConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    neurogenesis: NeurogenesisConfig = Field(default_factory=NeurogenesisConfig)
    continual: ContinualConfig = Field(default_factory=ContinualConfig)
    lifecycle: LifecycleConfig = Field(default_factory=LifecycleConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    genome: GenomeConfig = Field(default_factory=GenomeConfig)
    evolution: EvolutionConfig = Field(default_factory=EvolutionConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    distributed: DistributedConfig = Field(default_factory=DistributedConfig)

    @model_validator(mode="after")
    def _check_schema(self) -> MoESystemConfig:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(
                f"Unsupported config schema_version={self.schema_version}; "
                f"supported={SUPPORTED_SCHEMA_VERSIONS}"
            )
        if self.schema_version != CONFIG_SCHEMA_VERSION:
            raise ValueError(
                f"Configuration must be migrated to schema_version={CONFIG_SCHEMA_VERSION} "
                "before use (call migrate_config/from_dict)."
            )
        if self.distributed.enabled and self.distributed.world_size < 2:
            raise ValueError("distributed.enabled requires world_size >= 2")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MoESystemConfig:
        migrated = migrate_config(data)
        try:
            return cls.model_validate(migrated)
        except ValidationError as exc:
            raise ConfigError(_format_validation_error(exc)) from exc

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        temporary = os.path.abspath(path) + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, ensure_ascii=False)
        os.replace(temporary, path)

    @classmethod
    def load_json(cls, path: str) -> MoESystemConfig:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict):
            raise ConfigError(f"Configuration root must be an object, got {type(payload).__name__}")
        return cls.from_dict(payload)


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors():
        location = ".".join(str(item) for item in error["loc"])
        parts.append(f"{location or '<root>'}: {error['msg']}")
    return "Invalid configuration: " + "; ".join(parts)


def migrate_config(data: dict[str, Any]) -> dict[str, Any]:
    """Migrate legacy configuration documents to the current schema.

    D-MoE 2.0 documents had no ``schema_version``.  Migration is explicit and
    non-destructive: the input dictionary is never mutated.
    """
    if not isinstance(data, dict):
        raise ConfigError("Configuration must be a JSON object")
    migrated = json.loads(json.dumps(data))  # deep copy of JSON-compatible data
    version = migrated.get("schema_version", 1)
    if not isinstance(version, int) or version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ConfigError(f"Unknown schema_version={version!r}")
    if version == 1:
        # v1 -> v2: telemetry/config nesting was introduced; add defaults.
        migrated["schema_version"] = 2
        version = 2
    if version == 2:
        # v2 -> v3: runtime/memory/genome/evolution/observability/distributed.
        migrated["schema_version"] = 3
        migrated.setdefault("continual", {})
        if isinstance(migrated["continual"], dict):
            migrated["continual"].setdefault("enable_ewc", True)
            migrated["continual"].setdefault("enable_replay", True)
            migrated["continual"].setdefault("enable_distillation", True)
            migrated["continual"].setdefault("enable_lwf", False)
            migrated["continual"].setdefault("enable_gradient_projection", False)
        migrated.setdefault("runtime", {})
        migrated.setdefault("memory", {})
        migrated.setdefault("genome", {})
        migrated.setdefault("evolution", {})
        migrated.setdefault("observability", {})
        migrated.setdefault("distributed", {})
        migrated.setdefault(
            "training",
            {},
        )
        if isinstance(migrated["training"], dict):
            migrated["training"].setdefault("require_validation_dataset", False)
            migrated["training"].setdefault("leakage_check", True)
        version = 3
    if version != CONFIG_SCHEMA_VERSION:
        raise ConfigError(f"Migration path for schema_version={version} is not implemented")
    migrated["schema_version"] = CONFIG_SCHEMA_VERSION
    return migrated
