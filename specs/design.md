# D-MoE 3.0 — Design

- **Status:** `ACTIVE`
- **Scope:** High-level control flow, data contract, expert lifecycle and invariants.
- **Implementation:** See linked component specs; this document is an orientation map.
- **Verification:** `pytest tests/ -q`; `python -m experiments.zero_downtime_demo`.
- **Limitations:** CPU/synthetic evidence only; no real model, GPU, live vLLM or multi-node.

---

## 1. Plane Overview

D-MoE 3.0 separates four planes:

| Plane | Purpose | Entry point |
| :--- | :--- | :--- |
| Control Plane | Config, policy, audit, provenance, governance | `config.py`, `core/`, `security/`, `intelligence/` |
| Evolution Plane | Genome, mutation, split, prune, consolidation | `expert_genome/`, `evolution/`, `consolidation/` |
| Inference Plane | Versioned serving, leases, memory, backends | `runtime/` |
| Observability Plane | Metrics, logs, traces, snapshot, dashboard | `observability/`, `dashboard/` |

## 2. Control Flow

```mermaid
flowchart TD
    Q[Request] --> G[Active model + routing metrics]
    G --> N{Novelty / feedback}
    N -- None/positive --> L[Local answer]
    N -- novel/negative --> T{Teacher mode}
    T -- mock --> M[MockTeacher: synthetic label]
    T -- production --> P[ProductionTeacher: retry/rate-limit]
    M --> B[ExperienceBuffer v3]
    P --> B
    B --> C{Validated threshold}
    C -- no --> W[Wait]
    C -- yes --> V{Holdout available?}
    V -- no --> U[Train but mark UNVERIFIED]
    V -- yes --> S[Atomic surgery N -> N+1]
    S --> F[Freeze base + exact integrity snapshot]
    F --> TR[Transactional training + continual learning]
    TR --> E{Validation + integrity}
    E -- fail --> R[Rollback structure + tensors]
    E -- pass --> K[Candidate model version]
    K --> PP{PromotionPolicy}
    PP -- FAIL --> H[Candidate retained; active unchanged]
    PP -- PASS --> SW[Atomic pointer swap + leases]
    SW --> L
```

## 3. Data Contract

```mermaid
flowchart LR
    D[Versioned dataset] --> E[Tokenized single pass]
    E --> M[Model logits]
    M --> W[Token-weighted NLL]
    W --> R[ExperimentRecord]
    R --> Reg[(Immutable registry)]
    R --> A[Aggregates with 95% CI]
    A --> Rep[Markdown report]
```

## 4. Expert Genome Lifecycle

Actual `GenomeState` values:

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> TRAINING
    CREATED --> CANDIDATE
    CREATED --> ARCHIVED
    TRAINING --> CANDIDATE
    TRAINING --> DEGRADED
    TRAINING --> ARCHIVED
    CANDIDATE --> SHADOW_VALIDATION
    CANDIDATE --> APPROVED
    CANDIDATE --> TRAINING
    CANDIDATE --> ARCHIVED
    SHADOW_VALIDATION --> APPROVED
    SHADOW_VALIDATION --> DEGRADED
    SHADOW_VALIDATION --> ROLLED_BACK
    SHADOW_VALIDATION --> ARCHIVED
    APPROVED --> ACTIVE
    APPROVED --> ARCHIVED
    APPROVED --> ROLLED_BACK
    ACTIVE --> DEGRADED
    ACTIVE --> ARCHIVED
    ACTIVE --> ROLLED_BACK
    ACTIVE --> SHADOW_VALIDATION
    DEGRADED --> ROLLED_BACK
    DEGRADED --> TRAINING
    DEGRADED --> ARCHIVED
    ARCHIVED --> ROLLED_BACK
    ARCHIVED --> ACTIVE
    ROLLED_BACK --> ARCHIVED
    ROLLED_BACK --> TRAINING
    ROLLED_BACK --> ACTIVE
```

`APPROVED`/`ACTIVE` require a passing evaluation and verified artifacts. See `02-architecture/EXPERT_LIFECYCLE.md`.

## 5. Key Invariants

1. Random weights are never labelled real.
2. Mock teacher output is always labelled synthetic.
3. Base parameter bytes are exactly preserved or the transaction rolls back.
4. Multi-layer surgery is all-or-nothing.
5. Loss/PPL are token-weighted.
6. Pruning requires utility below threshold for N quarantine cycles.
7. Synthetic evidence caps validation at `SYNTHETICALLY_VALIDATED`.
8. Checkpoints are loaded without arbitrary code execution.
9. A leased version is never archived or evicted.
10. A candidate with a mismatched fingerprint is never promoted.

## 6. Failure Strategy

- **Validation errors:** raise domain exceptions; never silent fallback.
- **Structural failure:** rollback snapshot (structure + config + tensors).
- **Training divergence/NaN/regression:** rollback to pre-surgery snapshot.
- **Teacher failure:** bounded retry then explicit unavailability.
- **Security failure:** fail closed.
- **Promotion failure:** keep active version; candidate remains inactive.
- **Memory pressure:** evict unleased entries; reject oversized acquisition.

## 7. Status

This design is implemented to the extent described in `REQUIREMENTS_MATRIX.md`. Items blocked by real-model, GPU, live vLLM, multi-node or human review are not claimed.
