"""P6: hardware planning with a functional CPU path."""

from __future__ import annotations

import torch

from dynamic_moe_system.config import ExecutionConfig
from dynamic_moe_system.execution import plan_training
from dynamic_moe_system.hardware import HardwareProfile


def _cpu_profile(ram_available_mb: float = 8192.0) -> HardwareProfile:
    return HardwareProfile(
        device=torch.device("cpu"),
        device_type="cpu",
        device_name="CPU",
        cuda_available=False,
        gpu_count=0,
        vram_total_mb=0.0,
        vram_allocated_mb=0.0,
        vram_reserved_mb=0.0,
        vram_usage_pct=0.0,
        ram_total_mb=16384.0,
        ram_available_mb=ram_available_mb,
        ram_usage_pct=50.0,
        supports_fp16=False,
        supports_bf16=False,
        recommended_dtype=torch.float32,
    )


def test_cpu_plan_is_functional_and_never_assumes_cuda():
    plan = plan_training(
        model_parameters=1_000_000,
        sequence_length=128,
        requested_batch_size=8,
        config=ExecutionConfig(),
        hardware=_cpu_profile(8192.0),
    )
    assert plan.device == "cpu"
    assert plan.device_type == "cpu"
    assert plan.batch_size >= 1
    assert plan.mixed_precision == "none"
    assert "CPU plan" in plan.notes
    assert plan.gradient_accumulation_steps >= 1


def test_large_model_falls_back_to_smaller_batch_and_accumulation():
    plan = plan_training(
        model_parameters=2_000_000_000,
        sequence_length=512,
        requested_batch_size=16,
        config=ExecutionConfig(max_batch_size=16),
        hardware=_cpu_profile(512.0),
    )
    assert plan.batch_size == 1
    assert plan.gradient_accumulation_steps == 16
    assert plan.device == "cpu"
