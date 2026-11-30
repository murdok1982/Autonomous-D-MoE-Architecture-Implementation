# GPU Scheduler — D-MoE 3.0

- **Status:** `SPECIFIED` / `NOT_IMPLEMENTED` (no scheduler module)
- **Scope:** Intended GPU resource scheduling contract. This document does not claim an implementation.
- **Implementation:** None. `dynamic_moe_system/execution/` contains only `__init__.py`. Related CPU planning exists in `dynamic_moe_system/hardware.py`.
- **Verification:** Not executable. `tests/gpu/test_cuda_contract.py` is skipped (no CUDA).
- **Limitations:** No GPU hardware, no CUDA execution, no VRAM scheduler, no mixed-precision or offload validation.

---

## 1. Current State

There is **no GPU scheduler** in the repository. The following exist:

| Capability | Path | Status |
| :--- | :--- | :--- |
| Hardware detection | `dynamic_moe_system/hardware.py` | Implemented, CPU-tested |
| CPU batch planning | `hardware.py` / `execution` planner | Implemented, CPU-tested |
| Backend capability declaration | `runtime/backends.py` | Declared; GPU untested |
| CUDA contract tests | `tests/gpu/test_cuda_contract.py` | Skipped: no CUDA |
| vLLM control plane | `runtime/vllm_adapter.py` | Optional, not live |

## 2. Why This Document Exists

The specification tree requires a GPU scheduler document, but inventing an implementation would violate the project's honesty rules. This document records the **intended** contract and the **actual** gap.

## 3. Intended Contract (Not Implemented)

If implemented, a scheduler should:

1. Enumerate devices and capabilities.
2. Estimate per-expert and per-batch VRAM.
3. Admit a batch only if it fits; otherwise reduce batch or offload.
4. Reserve memory for activations, optimizer state and KV cache.
5. Serialize or queue work per device.
6. Respect leases: never evict/offload an in-use expert.
7. Expose metrics: utilization, OOM count, queue depth, evictions.
8. Fail closed on unsupported operations.

## 4. Proposed Interfaces (Design Only)

```text
GpuScheduler.plan(workload, profile) -> GpuPlan
GpuPlan.assignments: list[DeviceAssignment]
GpuPlan.estimated_vram_bytes
GpuPlan.rejected_reason: str | None
GpuScheduler.submit(job) -> JobHandle
GpuScheduler.metrics() -> dict
```

These names are **not** present in the codebase. They are a design proposal.

## 5. Risks of Implementing Without Hardware

- Unvalidated VRAM estimates can cause OOM in production.
- CUDA graph capture is incompatible with dynamic expert counts.
- Mixed precision and offload behavior differ by architecture.
- Scheduling bugs can silently degrade throughput.
- No NCCL/multi-GPU evidence exists.

## 6. Minimum Validation Required

1. A CUDA runner with at least one GPU.
2. `tests/gpu/test_cuda_contract.py` passing unskipped.
3. OOM injection and recovery tests.
4. VRAM measurement against estimates.
5. Lease/offload interaction tests.
6. Multi-GPU collective smoke (NCCL) if claiming multi-GPU.

## 7. Status

`SPECIFIED` / `NOT_IMPLEMENTED` / `BLOCKED`. No GPU scheduling claim is made anywhere in this specification tree.
