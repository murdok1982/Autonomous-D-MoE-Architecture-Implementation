"""
MÓDULO: dynamic_moe_system/hardware.py
DESCRIPCIÓN: Detección automática y gestión consciente de hardware (CPU, CUDA, VRAM, RAM, dtypes).
INVARIANTE: Ninguna función debe asumir ciegamente la existencia de CUDA ni hardcodear "cuda".
"""

import os
import psutil
from dataclasses import dataclass
from typing import Dict, Any, Optional
import torch


@dataclass
class HardwareProfile:
    device: torch.device
    device_type: str  # "cpu", "cuda", "mps", etc.
    device_name: str
    cuda_available: bool
    gpu_count: int
    vram_total_mb: float
    vram_allocated_mb: float
    vram_reserved_mb: float
    vram_usage_pct: float
    ram_total_mb: float
    ram_available_mb: float
    ram_usage_pct: float
    supports_fp16: bool
    supports_bf16: bool
    recommended_dtype: torch.dtype

    def to_dict(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "device_type": self.device_type,
            "device_name": self.device_name,
            "cuda_available": self.cuda_available,
            "gpu_count": self.gpu_count,
            "vram_total_mb": round(self.vram_total_mb, 2),
            "vram_allocated_mb": round(self.vram_allocated_mb, 2),
            "vram_reserved_mb": round(self.vram_reserved_mb, 2),
            "vram_usage_pct": round(self.vram_usage_pct, 2),
            "ram_total_mb": round(self.ram_total_mb, 2),
            "ram_available_mb": round(self.ram_available_mb, 2),
            "ram_usage_pct": round(self.ram_usage_pct, 2),
            "supports_fp16": self.supports_fp16,
            "supports_bf16": self.supports_bf16,
            "recommended_dtype": str(self.recommended_dtype),
        }


def detect_hardware(preferred_device: Optional[str] = None) -> HardwareProfile:
    """
    Inspecciona exhaustivamente el entorno de hardware y retorna un perfil completo
    con fallbacks seguros y tipos de datos recomendados.
    """
    cuda_available = torch.cuda.is_available()
    gpu_count = torch.cuda.device_count() if cuda_available else 0

    if preferred_device:
        if preferred_device.startswith("cuda") and not cuda_available:
            device = torch.device("cpu")
        else:
            try:
                device = torch.device(preferred_device)
            except Exception:
                device = torch.device("cuda:0" if cuda_available else "cpu")
    else:
        device = torch.device("cuda:0" if cuda_available else "cpu")

    device_type = device.type
    device_name = "CPU"
    vram_total = 0.0
    vram_allocated = 0.0
    vram_reserved = 0.0
    vram_usage_pct = 0.0

    if cuda_available and device_type == "cuda":
        idx = device.index if device.index is not None else 0
        device_name = torch.cuda.get_device_name(idx)
        props = torch.cuda.get_device_properties(idx)
        vram_total = props.total_memory / (1024 * 1024)
        vram_allocated = torch.cuda.memory_allocated(idx) / (1024 * 1024)
        vram_reserved = torch.cuda.memory_reserved(idx) / (1024 * 1024)
        vram_usage_pct = (vram_allocated / vram_total * 100.0) if vram_total > 0 else 0.0
        supports_fp16 = True
        # bfloat16 soportado en arquitecturas Ampere (sm_80) o superior
        supports_bf16 = torch.cuda.is_bf16_supported() if hasattr(torch.cuda, "is_bf16_supported") else False
        recommended_dtype = torch.bfloat16 if supports_bf16 else torch.float16
    else:
        supports_fp16 = False
        supports_bf16 = False
        recommended_dtype = torch.float32

    # Memoria RAM del sistema
    mem = psutil.virtual_memory()
    ram_total = mem.total / (1024 * 1024)
    ram_available = mem.available / (1024 * 1024)
    ram_usage_pct = mem.percent

    return HardwareProfile(
        device=device,
        device_type=device_type,
        device_name=device_name,
        cuda_available=cuda_available,
        gpu_count=gpu_count,
        vram_total_mb=vram_total,
        vram_allocated_mb=vram_allocated,
        vram_reserved_mb=vram_reserved,
        vram_usage_pct=vram_usage_pct,
        ram_total_mb=ram_total,
        ram_available_mb=ram_available,
        ram_usage_pct=ram_usage_pct,
        supports_fp16=supports_fp16,
        supports_bf16=supports_bf16,
        recommended_dtype=recommended_dtype,
    )
