"""Hardware-aware execution planning with a functional CPU path."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from dynamic_moe_system.config import ExecutionConfig
from dynamic_moe_system.hardware import HardwareProfile, detect_hardware


class ResourcePlanError(RuntimeError):
    """Raised when the requested execution plan is not viable."""


@dataclass
class ResourcePlan:
    device: str
    device_type: str
    batch_size: int
    gradient_accumulation_steps: int
    mixed_precision: str
    gradient_checkpointing: bool
    quantization: str
    cpu_offload: bool
    estimated_model_mb: float
    estimated_activation_mb: float
    notes: str
    hardware: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_training(
    model_parameters: int,
    sequence_length: int = 512,
    requested_batch_size: int | None = None,
    config: ExecutionConfig | None = None,
    hardware: HardwareProfile | None = None,
) -> ResourcePlan:
    config = config or ExecutionConfig()
    profile = hardware or detect_hardware()

    if model_parameters <= 0:
        raise ResourcePlanError("model_parameters must be positive")
    if sequence_length <= 0:
        raise ResourcePlanError("sequence_length must be positive")

    dtype_bytes = 4
    model_mb = model_parameters * dtype_bytes / (1024 * 1024)
    # Rough activation estimate; deliberately conservative and documented.
    activation_mb_per_sample = (sequence_length * 64 * dtype_bytes) / (1024 * 1024)
    requested = requested_batch_size or config.max_batch_size

    if profile.device_type == "cuda" and profile.vram_total_mb > 0:
        free_mb = max(profile.vram_total_mb - profile.vram_allocated_mb, 0.0)
        budget = free_mb * (config.target_vram_pct / 100.0)
        available_for_activations = max(budget - model_mb, activation_mb_per_sample)
        max_batch = int(available_for_activations / max(activation_mb_per_sample, 1e-6))
        mixed = "bf16" if profile.supports_bf16 else ("fp16" if profile.supports_fp16 else "none")
        device = str(profile.device)
        cpu_offload = budget < model_mb
        notes = "CUDA plan derived from current free VRAM."
    else:
        free_mb = max(profile.ram_available_mb, 0.0)
        budget = free_mb * (config.target_ram_pct / 100.0)
        available_for_activations = max(budget - model_mb, activation_mb_per_sample)
        max_batch = int(available_for_activations / max(activation_mb_per_sample, 1e-6))
        mixed = "none"
        device = "cpu"
        cpu_offload = False
        notes = "CPU plan derived from available system RAM; mixed precision disabled."

    batch = max(config.min_batch_size, min(requested, config.max_batch_size, max(1, max_batch)))
    if batch < config.min_batch_size:
        raise ResourcePlanError("Insufficient memory for the minimum batch size.")

    grad_accum = max(1, (requested + batch - 1) // batch)
    gradient_checkpointing = bool(config.enable_gradient_checkpointing and model_mb > 256)

    return ResourcePlan(
        device=device,
        device_type=profile.device_type,
        batch_size=batch,
        gradient_accumulation_steps=grad_accum,
        mixed_precision=mixed,
        gradient_checkpointing=gradient_checkpointing,
        quantization="none",
        cpu_offload=cpu_offload,
        estimated_model_mb=round(model_mb, 2),
        estimated_activation_mb=round(activation_mb_per_sample * batch, 2),
        notes=notes,
        hardware=profile.to_dict(),
    )
