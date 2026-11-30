"""Zero-downtime runtime: inference plane, memory hierarchy and backends."""

from dynamic_moe_system.runtime.backends import (
    BACKENDS,
    BackendCapabilities,
    UnsupportedBackendOperation,
    assert_operation_supported,
    describe_backend,
    detect_backend,
)
from dynamic_moe_system.runtime.controller import (
    CandidateJob,
    CandidateMemoryError,
    TrainingStatus,
    ZeroDowntimeController,
)
from dynamic_moe_system.runtime.inference import (
    InferencePlane,
    InferencePlaneError,
    PromotionRejected,
    ShadowResult,
    VersionNotFound,
)
from dynamic_moe_system.runtime.memory import (
    EvictionError,
    ExpertMemoryManager,
    MemoryPressureError,
    Tier,
)
from dynamic_moe_system.runtime.versions import ModelVersion, VersionState, model_fingerprint, new_version
from dynamic_moe_system.runtime.vllm_adapter import VLLMControlPlane, VLLMStatus, VLLMUnavailable, probe_vllm

__all__ = [
    "BACKENDS",
    "BackendCapabilities",
    "CandidateJob",
    "CandidateMemoryError",
    "EvictionError",
    "ExpertMemoryManager",
    "InferencePlane",
    "InferencePlaneError",
    "MemoryPressureError",
    "ModelVersion",
    "PromotionRejected",
    "ShadowResult",
    "Tier",
    "TrainingStatus",
    "UnsupportedBackendOperation",
    "VLLMControlPlane",
    "VLLMStatus",
    "VLLMUnavailable",
    "VersionNotFound",
    "VersionState",
    "ZeroDowntimeController",
    "assert_operation_supported",
    "describe_backend",
    "detect_backend",
    "model_fingerprint",
    "new_version",
    "probe_vllm",
]
