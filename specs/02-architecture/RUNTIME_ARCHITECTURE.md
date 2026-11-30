# Runtime Architecture — D-MoE 3.0

- **Status:** `SYNTHETICALLY_VALIDATED` (process-local CPU)
- **Scope:** Version management, leases, promotion, memory, backends and controller.
- **Implementation:** `dynamic_moe_system/runtime/`
- **Verification:** `pytest tests/integration/test_zero_downtime_runtime.py tests/unit/test_memory_manager.py -q`; `python -m experiments.zero_downtime_demo`
- **Limitations:** No GPU, live vLLM, multi-process or multi-node execution.

---

## 1. Runtime Components

```mermaid
flowchart LR
    subgraph Controller["ZeroDowntimeController"]
        JOB["CandidateJob<br/>RUNNING / COMPLETED / FAILED"]
        TRAIN["train_candidate()"]
        EVAL["evaluate_and_promote()"]
    end

    subgraph Plane["InferencePlane"]
        REG["Version registry<br/>id -> ModelVersion"]
        ACTIVE["Active pointer"]
        LEASE["Leases<br/>per version"]
        DRAIN["drain(timeout)"]
        SHADOW["shadow()"]
        ROLL["rollback()"]
        FP["model_fingerprint()"]
    end

    subgraph Memory["ExpertMemoryManager"]
        L1["L1 loaded"]
        L2["L2 warm"]
        L3["L3 safetensors"]
        EVICT["LRU / LFU / hybrid"]
    end

    subgraph Backend["Backend layer"]
        CAP["BackendCapabilities"]
        EAGER["torch_eager"]
        COMP["torch_compile<br/>documented only"]
        VLLM["vLLM control plane<br/>optional"]
    end

    TRAIN --> JOB
    JOB --> REG
    EVAL --> FP
    EVAL --> ACTIVE
    ACTIVE --> LEASE
    LEASE --> L1
    L1 --> L2
    L2 --> L3
    EVICT --> L1
    EVICT --> L2
    DRAIN --> LEASE
    SHADOW --> REG
    ROLL --> ACTIVE
    CAP --> EAGER
    CAP --> COMP
    CAP --> VLLM
```

## 2. Version Lifecycle

`ModelVersion.state` transitions:

Actual `VersionState` values are `CANDIDATE`, `ACTIVE`, `DRAINING`, `ARCHIVED`, `ROLLED_BACK`. There is no `TRAINING` state; training is tracked separately in the controller job and `InferencePlane._training_candidates`.

```text
CANDIDATE --promote--> ACTIVE --promote new--> DRAINING --leases drain--> ARCHIVED
CANDIDATE --archive--> ARCHIVED
ACTIVE or DRAINING --rollback--> ROLLED_BACK
CANDIDATE --failed gate--> CANDIDATE (unchanged)
```

Promotion checks:

1. Candidate is not already `ACTIVE`, `ARCHIVED` or `ROLLED_BACK`.
2. Policy decision is `PASS` unless `force=True`.
3. `model_fingerprint(candidate.model)` equals the registered `fingerprint`.
4. Under lock: previous active becomes `DRAINING`, candidate becomes `ACTIVE`, pointer swaps.
5. `MODEL_PROMOTED` event is published.

Rollback:

1. Requires `_previous_active_id`.
2. Restores that version to `ACTIVE`.
3. Marks current as `ROLLED_BACK`.
4. Publishes `MODEL_ROLLED_BACK`.

## 3. Lease Semantics

```mermaid
sequenceDiagram
    participant R1 as Request A
    participant R2 as Request B
    participant P as InferencePlane
    participant V1 as v1 ACTIVE
    participant V2 as v2 Candidate

    R1->>P: acquire()
    P-->>R1: lease(v1), leases=1
    Note over P: promote(v2)
    P->>V1: state=DRAINING
    P->>V2: state=ACTIVE
    R2->>P: acquire()
    P-->>R2: lease(v2), leases=1
    R1->>P: release(v1), leases=0
    Note over P: v1 may now be archived
```

A lease is a context manager. It increments on enter and decrements on exit in a `finally` path. `archive()` refuses if `leases > 0`. `drain()` waits until no non-active version has leases.

## 4. Zero-Downtime Training

`ZeroDowntimeController.train_candidate()`:

1. Creates a candidate by deep-copying the active model.
2. Registers it as a `ModelVersion` (new fingerprint).
3. Runs the training function in a background thread.
4. Inference continues on the active version; there is no global inference lock.
5. On completion, candidate metrics are recorded.
6. `evaluate_and_promote()` builds `PromotionEvidence` and calls `PromotionPolicy.evaluate()`.
7. `InferencePlane.promote()` is called only if the gate passes.
8. `wait()` and `status()` expose job state.

**Measured demo:** over 100 requests served during training; active fingerprint unchanged; promotion `PASS`; rollback `OK`.

## 5. Shadow Mode

`shadow(candidate_id, operation, agreement)`:

- Acquires the active lease, runs `operation`.
- Acquires the candidate lease, runs the same `operation`.
- Computes optional agreement.
- Updates candidate `shadow_samples` and rolling agreement.
- Never changes the active pointer.
- Publishes `SHADOW_COMPARISON`.

Shadow execution doubles compute and is not free. It is not enabled by default in the demo.

## 6. Memory Manager

Tiers:

| Tier | Meaning | Backing |
| :--- | :--- | :--- |
| L1 | Loaded tensors | RAM |
| L2 | Warm, loaded but secondary | RAM (separate budget) |
| L3 | Cold | safetensors on disk |

`acquire()`:

1. Lookup entry; load from L3 if needed.
2. Ensure budget by evicting unleased entries.
3. Increment lease.
4. Return cloned tensors.

`release()` decrements the lease. `_select_victim()` supports LRU, LFU and hybrid scoring. Pinned or leased entries are never victims. Oversized entries under pressure raise `MemoryPressureError`.

**Limitation:** L2 is a bookkeeping tier in the same process, not a separate device or NUMA region.

## 7. Backend Selection

`BACKENDS` declares:

| Backend | Atomic swap | Leases | In-place update | KV preserved | Tested here |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `torch_eager` | yes | yes | no | no | yes |
| `torch_compile` | yes | yes | no | no | no |
| `cuda_graphs` | yes | yes | no | no | no |
| `vllm` | yes | yes | no | no | no |

`assert_operation_supported()` raises `UnsupportedBackendOperation` for unsupported capability queries.

## 8. vLLM Control Plane

`VLLMControlPlane`:

- `probe_vllm()` reports installed/version or unavailable.
- `build_engine()` requires vLLM and a factory.
- `promote()` builds a new engine, swaps reference, shuts down the old engine.
- `generate()` delegates to the engine.
- It never returns a fake engine.

**Status:** `BLOCKED` for live execution; no vLLM installed.

## 9. Failure Matrix

| Failure | Detection | Behavior |
| :--- | :--- | :--- |
| Candidate trained in place | Fingerprint mismatch | Promotion rejected |
| Policy failure | `GateResult.FAIL` | Candidate retained, active unchanged |
| Lease held during archive | `leases > 0` | Archive raises |
| Drain timeout | Deadline | `drain()` returns `False` |
| Memory over budget | `_make_room` fails | `MemoryPressureError` |
| Unsupported backend op | Capability check | Raises |
| vLLM missing | `probe_vllm` | `VLLMUnavailable` |

## 10. Concurrency Model

- `InferencePlane` uses a `threading.RLock` and `Condition`.
- `run_inference` does not hold the lock during the forward pass; only registration/lease bookkeeping is locked.
- `ZeroDowntimeController` runs training in a daemon thread and tracks job state under a lock.
- This is thread-safe within one process. It is **not** process-safe or distributed.

## 11. Verification

```bash
pytest tests/integration/test_zero_downtime_runtime.py tests/unit/test_memory_manager.py -q
python -m experiments.zero_downtime_demo
```

Expected demo fields: over 100 requests, fingerprint unchanged `true`, promotion `PASS`, rollback version present.

## 12. Limitations

- Process-local only; no shared active pointer.
- No request queue, rate limiting or backpressure.
- No GPU memory manager; VRAM is planned, not enforced.
- `torch_compile`, CUDA graphs and vLLM are declared but not executed here.
- No persistence of the active pointer across restarts.
- No latency SLO or load test.
