# D-MoE 2.0 — Design

## Control flow

```mermaid
flowchart TD
    Q[Query] --> G[Local generation + routing metrics]
    G --> N{Novelty / feedback}
    N -- None/positive --> L[Local answer]
    N -- novel/negative --> T{Teacher mode}
    T -- mock --> M[MockTeacher: synthetic label]
    T -- production --> P[ProductionTeacher: retry/rate-limit]
    M --> B[ExperienceBuffer v3]
    P --> B
    B --> C{Threshold reached}
    C -- yes --> S[Atomic surgery N -> N+1]
    S --> F[Freeze base + exact integrity snapshot]
    F --> TR[Transactional training]
    TR --> V{Validation + integrity}
    V -- fail --> R[Rollback structure + tensors]
    V -- pass --> K[Save checkpoint + metadata]
```

## Data contract

```mermaid
flowchart LR
    D[Versioned dataset] --> E[Tokenized single pass]
    E --> M[Model logits]
    M --> W[Token-weighted NLL]
    W --> R[ExperimentRecord]
    R --> Reg[(Immutable registry)]
```

## Expert lifecycle

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> INITIALIZED
    INITIALIZED --> TRAINING
    TRAINING --> EVALUATING
    EVALUATING --> ACTIVE
    ACTIVE --> FROZEN
    FROZEN --> ACTIVE
    ACTIVE --> MERGING
    MERGING --> ACTIVE
    ACTIVE --> PRUNING
    PRUNING --> RETIRED
    RETIRED --> RECOVERABLE
    RECOVERABLE --> ACTIVE
```

## Key invariants
1. Random weights are never labelled real.
2. Mock teacher output is always labelled synthetic.
3. Base parameter bytes are exactly preserved or the transaction rolls back.
4. Multi-layer surgery is all-or-nothing.
5. Loss/PPL are token-weighted.
6. Pruning requires frequency **and** utility agreement.
7. Synthetic evidence caps validation at `SYNTHETICALLY_VALIDATED`.
8. Checkpoints are loaded without arbitrary code execution.

## Failure strategy
- **Validation errors:** raise domain exceptions, never silent fallback.
- **Structural failure:** rollback snapshot (structure + config + tensors).
- **Training divergence/NaN/regression:** rollback to pre-surgery snapshot.
- **Teacher failure:** bounded retry then explicit unavailability.
- **Security failure:** fail closed.
