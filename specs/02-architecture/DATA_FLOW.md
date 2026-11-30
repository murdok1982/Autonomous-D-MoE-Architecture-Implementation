# Data Flow — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `SYNTHETICALLY_VALIDATED` for the demo path
- **Scope:** Data movement between configuration, evolution, training, inference and observability.
- **Implementation:** See diagram node paths.
- **Verification:** `python -m experiments.zero_downtime_demo`, `pytest tests/integration/test_continual_trainer.py -q`
- **Limitations:** File-based state; no network queue, database or cross-process coordination.

---

## 1. Primary Data Objects

| Object | Producer | Consumer | Persistence |
| :--- | :--- | :--- | :--- |
| `MoESystemConfig` | Operator / JSON | All planes | JSON schema v3 |
| `ExperienceRecord` | Telemetry / buffer | Trainer | JSONL buffer |
| `ExpertGenome` | Genome manager | Evolution, registry | JSON |
| `ArtifactReference` | Artifact store | Genome, security | safetensors + SHA-256 |
| `PromotionEvidence` / `GateResult` | Controller / policy | Inference plane | In result artifacts |
| `ModelVersion` | Inference plane | Serving requests | In-memory |
| `ExperimentRecord` | Protocol / registry | Reports | JSONL |
| `ArtifactManifest` | Provenance builder | Registry, promotion | JSON + optional Ed25519 |
| `SystemSnapshot` | Observability | Dashboard | JSON |

## 2. Training and Evolution Flow

```mermaid
flowchart TD
    A["ExperienceBuffer<br/>validated samples"] --> B{"Leakage check"}
    B -- leak --> X["Blocked<br/>data_leakage"]
    B -- clean --> C["Explicit validation loader<br/>(optional but required in strict mode)"]
    C --> D["ContinualLearningEngine<br/>replay + EWC anchor + KD/LwF"]
    D --> E["AutonomousTrainer<br/>atomic surgery N -> N+1"]
    E --> F{"Training divergence?"}
    F -- yes --> R["Rollback snapshot<br/>structure + tensors"]
    F -- no --> G{"Validation performed?"}
    G -- no --> U["UNVERIFIED_NO_HOLDOUT"]
    G -- yes --> H["Baseline / after holdout loss"]
    H --> I["Genome record_evaluation"]
    I --> J{"PromotionPolicy"}
    J -- FAIL --> K["Candidate retained<br/>active unchanged"]
    J -- PASS --> L["InferencePlane.promote"]
```

**Data constraints:**
- Training rows and validation rows have disjoint content keys; overlap blocks the cycle.
- Replay samples come only from previously committed tasks.
- The teacher is a snapshot of the model before surgery; it is never trained.
- Base expert tensors are frozen; only the new expert and router are trainable.

## 3. Inference Request Flow

```mermaid
sequenceDiagram
    participant Client
    participant Plane as InferencePlane
    participant Lease as Version Lease
    participant Model as Active Model
    participant Events as EventBus

    Client->>Plane: execute(operation)
    Plane->>Plane: current() + acquire lock
    Plane->>Lease: increment leases
    Lease->>Model: forward pass
    Model-->>Lease: output
    Lease->>Plane: release lease
    Plane-->>Client: output
    Note over Plane,Events: Training does not hold this lock.
```

**Guarantees:**
- A request holds a lease for the duration of the forward pass.
- Promotion swaps the pointer; existing leases keep the old module alive.
- `drain()` waits for non-active leases before archiving.
- The active fingerprint is verified before promotion.

## 4. Evolution Data Flow

```text
Adapter tensors
  -> snapshot_expert
  -> mutate/copy/scale
  -> measure relative delta
  -> reject and restore OR commit
  -> EventBus EXPERT_MUTATED
  -> Genome MutationRecord
```

For split:

```text
Router logits on probe set
  -> softmax probabilities
  -> samples routed to source expert
  -> 2-means separation
  -> candidate clone + optional training
  -> evaluate baseline/candidate loss
  -> retention check
  -> accept (keep) or rollback (snapshot)
```

## 5. Security and Promotion Flow

```text
Checkpoint files
  -> path resolution under allowed root
  -> suffix allow-list
  -> safetensors load (or weights_only=True)
  -> SHA-256 manifest
  -> optional Ed25519 signature
  -> ModelRegistry.register
  -> ModelRegistry.approve (manifest + tests + security)
  -> ModelRegistry.promote
  -> DeploymentRecord
```

## 6. Experiment and Benchmark Flow

```text
ProtocolSpec
  -> MultiSeedProtocol.run(variant_fn, seed)
  -> variant_fn returns measured metrics
  -> ExperimentRecord (hardware, code version, datasets, limitations)
  -> ExperimentRegistry JSONL
  -> aggregate mean/std/95% CI
  -> BENCHMARK_REPORT.md
```

The protocol rejects any result whose `metrics_source` is not `measured`.

## 7. Observability Flow

```text
Plane operations
  -> MetricRegistry.inc/set/observe
  -> StructuredLogger.log (redacted)
  -> Tracer.span
  -> build_system_snapshot
  -> DashboardServer /api/snapshot
  -> static SPA panels
```

Metrics are in-process. The dashboard reads a snapshot provider; it never reads model tensors directly.

## 8. Data Retention and Deletion

| Data | Retention | Deletion |
| :--- | :--- | :--- |
| Audit events | Append-only | Manual file removal only |
| Genome revisions | Bounded (`max_revisions`, default 50) | Oldest pruned |
| Model versions | Bounded (`max_retained_versions`, default 3) | Archived versions pruned |
| Replay buffer | Capacity/byte bounded | Eviction by policy |
| Experiment registry | Append-only JSONL | No deletion API |
| Metrics/traces | In-memory, bounded spans | Process exit |

## 9. Data Integrity Rules

1. Content hashes are computed over bytes, not decoded tensors.
2. Manifests use canonical JSON excluding `signature` and `manifest_hash`.
3. Shard manifests store per-shard SHA-256 and total tensor keys.
4. Genome artifacts store dtype, shape and tensor count.
5. Registry writes use temp file + `os.replace`.
6. Event writes use append + `fsync`.

## 10. Limitations

- No transactional consistency across multiple files (genome JSON, artifact, event log).
- A crash between artifact write and registry write can leave an orphan artifact.
- No garbage collection for orphaned artifacts or old experiment records.
- No encryption at rest.
- No cross-process data flow; distributed mode does not share these stores.
