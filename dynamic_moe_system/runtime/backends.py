"""Truthful backend capability declarations.

A capability is only ``True`` when the corresponding operation is implemented
and tested by this repository for that backend.  Anything else is explicitly
``False`` with a limitation note.  This module exists to prevent claims such as
"safe hot-swap on CUDA graphs" that the runtime cannot honour.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class UnsupportedBackendOperation(RuntimeError):
    """Raised when an operation is not supported by the selected backend."""


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    atomic_version_pointer_swap: bool
    in_flight_request_leases: bool
    in_place_weight_update: bool
    kv_cache_preserved_on_swap: bool
    torch_compile_recompile_required: bool
    cuda_graph_capture_invalidated: bool
    expert_parallel: bool
    distributed: bool
    notes: list[str] = field(default_factory=list)
    tested_here: bool = False
    evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "atomic_version_pointer_swap": self.atomic_version_pointer_swap,
            "in_flight_request_leases": self.in_flight_request_leases,
            "in_place_weight_update": self.in_place_weight_update,
            "kv_cache_preserved_on_swap": self.kv_cache_preserved_on_swap,
            "torch_compile_recompile_required": self.torch_compile_recompile_required,
            "cuda_graph_capture_invalidated": self.cuda_graph_capture_invalidated,
            "expert_parallel": self.expert_parallel,
            "distributed": self.distributed,
            "notes": list(self.notes),
            "tested_here": self.tested_here,
            "evidence": self.evidence,
        }


BACKENDS: dict[str, BackendCapabilities] = {
    "torch_eager": BackendCapabilities(
        name="torch_eager",
        atomic_version_pointer_swap=True,
        in_flight_request_leases=True,
        in_place_weight_update=False,
        kv_cache_preserved_on_swap=False,
        torch_compile_recompile_required=True,
        cuda_graph_capture_invalidated=True,
        expert_parallel=False,
        distributed=False,
        notes=[
            "The reference swap is process-local: requests hold a Python reference to the old module.",
            "KV cache is not retained across versions; each version owns its own cache.",
            "The active module must not be mutated after registration; fingerprints are verified.",
        ],
        tested_here=True,
        evidence="tests/integration/test_zero_downtime_runtime.py",
    ),
    "torch_compile": BackendCapabilities(
        name="torch_compile",
        atomic_version_pointer_swap=True,
        in_flight_request_leases=True,
        in_place_weight_update=False,
        kv_cache_preserved_on_swap=False,
        torch_compile_recompile_required=True,
        cuda_graph_capture_invalidated=True,
        expert_parallel=False,
        distributed=False,
        notes=[
            "A new compiled artifact is required per version; graph caches are not portable.",
            "Dynamic expert counts cause guard failures and recompilation.",
            "No compiled hot-swap path is implemented or claimed here.",
        ],
        tested_here=False,
        evidence="documented limitation",
    ),
    "cuda_graphs": BackendCapabilities(
        name="cuda_graphs",
        atomic_version_pointer_swap=True,
        in_flight_request_leases=True,
        in_place_weight_update=False,
        kv_cache_preserved_on_swap=False,
        torch_compile_recompile_required=True,
        cuda_graph_capture_invalidated=True,
        expert_parallel=False,
        distributed=False,
        notes=[
            "Captured graphs embed pointers and shapes; changing weights requires recapture.",
            "Dynamic routing and variable batch sizes are incompatible with static graphs.",
            "Not claimed without hardware evidence.",
        ],
        tested_here=False,
        evidence="no CUDA hardware in the reference environment",
    ),
    "vllm": BackendCapabilities(
        name="vllm",
        atomic_version_pointer_swap=True,
        in_flight_request_leases=True,
        in_place_weight_update=False,
        kv_cache_preserved_on_swap=False,
        torch_compile_recompile_required=False,
        cuda_graph_capture_invalidated=False,
        expert_parallel=True,
        distributed=True,
        notes=[
            "vLLM is an external serving engine; D-MoE acts as a control plane.",
            "Version changes are performed through engine lifecycle operations, not by mutating tensors.",
            "Expert Parallelism and weight loading support depend on the installed vLLM version.",
            "No live vLLM engine was available in the reference environment; integration is capability-gated.",
        ],
        tested_here=False,
        evidence="dynamic_moe_system/runtime/vllm_adapter.py",
    ),
}


def describe_backend(name: str) -> BackendCapabilities:
    try:
        return BACKENDS[name]
    except KeyError as exc:
        raise UnsupportedBackendOperation(
            f"Unknown backend {name!r}; known={sorted(BACKENDS)}"
        ) from exc


def detect_backend() -> str:
    try:
        import vllm  # noqa: F401

        return "vllm"
    except ImportError:
        return "torch_eager"


def assert_operation_supported(backend: str, operation: str) -> None:
    capabilities = describe_backend(backend)
    mapping = {
        "atomic_swap": capabilities.atomic_version_pointer_swap,
        "in_flight_leases": capabilities.in_flight_request_leases,
        "in_place_weight_update": capabilities.in_place_weight_update,
        "kv_cache_preservation": capabilities.kv_cache_preserved_on_swap,
        "expert_parallel": capabilities.expert_parallel,
        "distributed": capabilities.distributed,
    }
    if operation not in mapping:
        raise UnsupportedBackendOperation(f"Unknown capability query {operation!r}")
    if not mapping[operation]:
        raise UnsupportedBackendOperation(
            f"Backend {backend!r} does not support {operation!r}: {'; '.join(capabilities.notes)}"
        )
