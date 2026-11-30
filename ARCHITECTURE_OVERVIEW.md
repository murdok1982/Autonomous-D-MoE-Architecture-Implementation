# Architecture Overview — D-MoE 3.0

## 1. System purpose

D-MoE 3.0 turns a dynamic-MoE prototype into a research platform that can:

1. Represent experts as persistent, versioned genomes.
2. Propose and execute reversible structural changes.
3. Train candidates in isolation while serving the active model.
4. Measure retention, forgetting and routing behavior.
5. Gate promotion through evidence and security policies.
6. Persist provenance, audit events and reproducible experiments.

It does **not** claim real-LLM improvement, GPU execution or multi-node operation in this reference environment.

## 2. Four planes

```mermaid
flowchart LR
    subgraph Inference
        A[Active version] --> B[Leases]
        B --> C[Shadow candidate]
    end
    subgraph Evolution
        D[Genome] --> E[Split/Mutate/Prune/Merge]
        E --> F[Candidate trainer]
        F --> G[Continual learning]
    end
    subgraph Control
        H[Promotion policy] --> I[Atomic swap]
        I --> J[Rollback]
        K[Model registry] --> H
    end
    subgraph Observability
        L[Events] --> M[Metrics/Traces]
        M --> N[Dashboard]
    end
    F --> H
    H --> A
    E --> L
    A --> M
```

| Plane | State ownership | Failure isolation |
| :--- | :--- | :--- |
| Inference | active version reference + leases | never mutated by evolution |
| Evolution | candidate copy, genome artifacts | failure rolls back candidate |
| Control | policies, approvals, deployment history | rejection leaves active intact |
| Observability | append-only events, metrics, snapshots | read-only dashboard |

## 3. Expert lifecycle

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> TRAINING
    CREATED --> CANDIDATE
    TRAINING --> CANDIDATE
    CANDIDATE --> SHADOW_VALIDATION
    SHADOW_VALIDATION --> APPROVED
    SHADOW_VALIDATION --> ROLLED_BACK
    APPROVED --> ACTIVE
    ACTIVE --> DEGRADED
    DEGRADED --> ROLLED_BACK
    ACTIVE --> ARCHIVED
    ARCHIVED --> ROLLED_BACK
    ROLLED_BACK --> TRAINING
```

Guard: APPROVED/ACTIVE requires a passing evaluation record and verified artifact hashes. Illegal transitions raise `GenomeTransitionError`.

## 4. Data contracts

### ExpertGenome (Pydantic v2)

`expert_id`, `parent_ids`, `generation`, `domain`, `architecture`, `specialization`, `weights[]` (`path`, `sha256`, `bytes`, `format`, `tensors`), `dataset_provenance`, `mutations[]`, `evaluation_history[]`, `activation_statistics`, `routing_statistics`, `computational_cost`, `compatibility`, `lifecycle_state`, `state_history`, `version`, timestamps.

### ExperimentRecord

Immutable; requires measured metrics, seed, dataset/version, hardware, config, validation status, limitations. `metrics_source` must be `measured`.

### ModelRecord

Model/version, checkpoint path, fingerprint, manifest hash, signature status, datasets, training, evaluations, approvals, deployment history, status.

## 5. Concurrency model

- `InferencePlane` holds `dict[version_id, ModelVersion]` and an active id under one `RLock/Condition`.
- `acquire` increments a lease; `release` decrements and archives a draining version at zero leases.
- `promote` verifies the candidate fingerprint, sets old ACTIVE→DRAINING, candidate→ACTIVE, swaps the id.
- `rollback` restores the previous retained id.
- No lock is held during model execution or training.
- Metrics/audit events are recorded outside critical model execution paths where possible.

## 6. Storage

| Artifact | Format | Integrity |
| :--- | :--- | :--- |
| Expert weights | safetensors | SHA-256 file hash + tensor count |
| Genome registry | JSON | atomic replace |
| Model registry | JSON | atomic replace |
| Audit events | JSONL | per-event SHA-256 chain |
| Experiments | JSONL | append + fsync, immutable IDs |
| Sharded checkpoints | safetensors + `shards.json` | per-tensor digest verification |
| Memory L3 | safetensors | content re-load verification |

## 7. Extension points

- Add a model adapter in `adapters.py` + capability record + test evidence.
- Add a routing strategy in `routing/strategies.py` + comparator test.
- Add an evolution operation with snapshot/rollback + audit event + policy gate.
- Add a continual-learning technique with a switch, loss term and ablation test.
- Add a backend capability record; do not claim unsupported operations.
- Add a research agent that returns proposals only; governance validates it.

## 8. Verified boundaries

| Capability | Status |
| :--- | :--- |
| CPU synthetic end-to-end | Verified |
| Concurrency/leases/promotion/rollback | Verified (process-local) |
| Expert genome/lineage/artifacts | Verified |
| Evolution operations | Verified (synthetic) |
| Continual learning wiring | Verified (unit/integration) |
| Memory hierarchy | Verified (CPU byte budgets) |
| 2-process gloo all-reduce | Verified |
| Real pre-trained MoE quality | Not evaluated |
| GPU execution | Not evaluated |
| Live vLLM | Not evaluated |
| Multi-node/expert-parallel | Not implemented |

## 9. Non-goals

- A universal router hyperparameter set.
- Treating simulations as measurements.
- Automatic promotion without evidence.
- In-place hot-swapping of compiled graphs or KV caches.
