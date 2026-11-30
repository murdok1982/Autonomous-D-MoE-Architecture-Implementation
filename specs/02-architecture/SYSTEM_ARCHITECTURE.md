# System Architecture — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `SYNTHETICALLY_VALIDATED` for the runtime demo
- **Scope:** Logical and physical architecture of the four planes.
- **Implementation roots:** `dynamic_moe_system/{core,expert_genome,evolution,continual_learning,runtime,routing,consolidation,security,observability,dashboard,distributed,intelligence,model_integration}`
- **Verification:** `pytest tests/ -q`; `python -m experiments.zero_downtime_demo`
- **Limitations:** CPU-only reference environment; no real checkpoint, GPU, live vLLM or multi-node execution.

---

## 1. Architectural Style

D-MoE 3.0 is a **modular monolith** with four explicit planes and file-backed state. There is no network control plane, no database and no multi-tenant server. All state is persisted as JSON, JSONL or safetensors under operator-controlled directories.

| Plane | Owns | Must not |
| :--- | :--- | :--- |
| **Control Plane** | Config, policies, event log, registries, security gates, governance | Mutate model tensors directly |
| **Evolution Plane** | Genome lifecycle, mutation, split, prune, consolidation | Serve inference or bypass promotion policy |
| **Inference Plane** | Active/candidate versions, leases, memory tiers, backend selection | Train or evolve experts |
| **Observability Plane** | Metrics, logs, traces, snapshots, read-only dashboard | Write to models or registries |

## 2. Container Diagram

```mermaid
flowchart TB
    subgraph CP["Control Plane"]
        CFG["config.py<br/>Pydantic v3 schema"]
        POL["core/policies.py<br/>PromotionPolicy"]
        EVT["core/events.py<br/>hash-chained EventBus"]
        SEC["security/*<br/>manifests · registry · scanner"]
        INT["intelligence/*<br/>proposal-only agents"]
    end

    subgraph EP["Evolution Plane"]
        GEN["expert_genome/*<br/>genome · artifacts · registry · lineage"]
        MUT["evolution/mutate.py"]
        SPL["evolution/split.py"]
        PRU["evolution/prune.py"]
        MET["evolution/meta.py"]
        CON["consolidation/*"]
    end

    subgraph IP["Inference Plane"]
        VER["runtime/versions.py"]
        INF["runtime/inference.py<br/>leases · atomic swap"]
        CTL["runtime/controller.py"]
        MEM["runtime/memory.py<br/>L1/L2/L3"]
        BE["runtime/backends.py<br/>truthful matrix"]
        VLLM["runtime/vllm_adapter.py<br/>optional control plane"]
    end

    subgraph OP["Observability Plane"]
        METR["observability/telemetry.py"]
        SNAP["observability/snapshot.py"]
        DASH["dashboard/server.py<br/>stdlib read-only API"]
    end

    CFG --> EP
    CFG --> IP
    POL --> CTL
    EVT -.-> EP
    EVT -.-> IP
    SEC --> POL
    GEN --> CON
    GEN --> MUT
    GEN --> SPL
    GEN --> PRU
    MET --> GEN
    CON --> CTL
    CTL --> INF
    INF --> MEM
    INF --> BE
    BE --> VLLM
    INF --> METR
    EP --> METR
    METR --> SNAP --> DASH
    INT --> POL
```

## 3. Deployment Units

| Unit | Type | Runtime |
| :--- | :--- | :--- |
| `dynamic_moe_system` | Python package | In-process library / CLI |
| `benchmarks` | Python package | CLI (`dmoe-benchmark`) |
| `experiments` | Scripts | `python -m experiments.*` |
| Dashboard | stdlib `ThreadingHTTPServer` | Localhost, read-only |
| Distributed smoke | `torch.multiprocessing` | 2 local gloo processes |
| State | Files | JSON/JSONL/safetensors |

## 4. Module Dependency Rules

1. `core` has no dependency on evolution, runtime or observability.
2. `config` is imported by all planes but imports no plane.
3. `expert_genome` may depend on `core`, adapters and security paths; it must not depend on `runtime`.
4. `evolution` may depend on `expert_genome` and adapters; it must not serve inference.
5. `runtime` may depend on `core`, security paths and hardware; it must not import evolution.
6. `observability` may be imported by any plane; it must not import evolution or runtime.
7. `dashboard` depends only on a snapshot provider callable.

These rules are architectural intent. They are not mechanically enforced by an import-linter; a future task should add one.

## 5. State Ownership

| State | Owner | Format | Atomicity |
| :--- | :--- | :--- | :--- |
| System config | Operator | JSON | temp + `os.replace` |
| Audit events | `EventBus` | JSONL append + `fsync` | append-only |
| Expert genome | `GenomeRegistry` | JSON | temp + `os.replace` |
| Expert weights | `ExpertArtifactStore` | safetensors | temp + replace |
| Quarantine cycles | `QuarantineManager` | JSON | temp + replace |
| Model versions | `InferencePlane` | in-memory | lock + condition |
| Model registry | `ModelRegistry` | JSON | temp + replace |
| Experiment records | `ExperimentRegistry` | JSONL | append |
| Metrics/traces | `MetricRegistry`/`Tracer` | in-memory | lock |
| Sharded checkpoint | `checkpoint_shard` | safetensors + JSON | per-shard hash |

## 6. Key Invariants

1. No candidate becomes active without a passing `GateResult` (unless an explicit `force` is used and recorded).
2. The active version's fingerprint must match the registered fingerprint; in-place mutation is rejected.
3. A leased version is never archived or evicted.
4. Expert promotion requires a passing evaluation and a verified artifact.
5. Mutation is bounded by relative delta and exactly revertible.
6. Pruning requires N quarantine cycles and archives before removal.
7. Training validation never reuses training rows.
8. Synthetic evidence is capped at `SYNTHETICALLY_VALIDATED`.
9. Unsupported backend operations raise; they do not silently degrade.
10. Dashboard endpoints are read-only.

## 7. Failure Domains

| Failure | Blast radius | Behavior |
| :--- | :--- | :--- |
| Candidate training diverges | Candidate only | Roll back candidate, active continues |
| Promotion policy fails | Candidate only | Candidate retained, active unchanged |
| Candidate weights mutate in place | Candidate only | Fingerprint check blocks promotion |
| Artifact corrupt | Candidate only | Manifest/artifact verification fails |
| Active process crash | Whole process | No persistence of active pointer; operator restarts |
| Registry file corrupt | Control plane | Load fails closed; no silent reset |
| Memory pressure | Inference | Evict unleased entries; reject oversized |
| Metrics backend down | Observability | In-process metrics continue; no alerting |

## 8. Scaling Boundaries

- The inference plane is process-local. It does not coordinate across workers.
- Expert memory is local; L3 is a directory, not shared storage.
- Placement planning exists, but no expert-parallel runtime consumes it.
- The dashboard is single-process and unauthenticated, bound to localhost by default.
- No multi-node consensus or distributed registry exists.

## 9. Status and Limitations

| Area | Status |
| :--- | :--- |
| Control/Evolution/Inference/Observability contracts | `TESTED` |
| Zero-downtime swap | `SYNTHETICALLY_VALIDATED` |
| Real-model quality | `BLOCKED` |
| GPU execution | `BLOCKED` |
| Live vLLM | `BLOCKED` |
| Multi-node | `BLOCKED` |

This architecture is suitable for research and controlled CPU experiments. It is **not** production-ready.
