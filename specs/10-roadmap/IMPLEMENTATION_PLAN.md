# Implementation Plan — D-MoE 3.0

- **Status:** `ACTIVE`
- **Scope:** Delivery phases A–G, dependencies and exit evidence.
- **Implementation:** Repository as of 2026-11-30.
- **Verification:** Phase gates listed per phase.
- **Limitations:** Phases involving real models, GPU, vLLM and multi-node remain blocked.

---

## 1. Phase Model

```mermaid
flowchart LR
    A["A · Foundation & Audit"] --> B["B · Core Engine"]
    B --> C["C · Continual Learning"]
    C --> D["D · Inference Plane"]
    D --> E["E · Intelligence & Observability"]
    E --> F["F · Distributed & Security"]
    F --> G["G · Scientific Validation"]
    G --> H{"Release gate"}
    H -- "real/GPU/vLLM/multi-node evidence" --> I["Blocked"]
    H -- "synthetic + CPU" --> J["Research release"]
```

## 2. Phase A — Foundation and Audit

| Item | Status |
| :--- | :--- |
| Repository audit | Complete |
| Baseline test report | Complete (historical: 98 tests; current 169) |
| Risk register | Complete (stale R-09) |
| Technical debt register | Complete (stale TD-02) |
| Strict config schema v3 | Complete |
| Packaging + CI | Complete |

**Exit evidence:** `specs/00-audit/`, `pyproject.toml`, config tests.

## 3. Phase B — Core Engine

| Item | Status |
| :--- | :--- |
| Expert genome + artifacts + registry + lineage | Complete, tested |
| Lifecycle state machine and gates | Complete, tested |
| Bounded mutation + exact revert | Complete, tested |
| Evidence-gated split + rollback | Complete, tested |
| Quarantined prune + restore | Complete, tested |
| Bandit strategy selection | Complete, tested |
| Functional consolidation + rollback | Complete, tested |

**Exit evidence:** `tests/unit/test_expert_genome.py`, `tests/unit/test_evolution_operations.py`, `tests/unit/test_consolidation_strategies.py`.

## 4. Phase C — Continual Learning

| Item | Status |
| :--- | :--- |
| Online EWC | Complete, tested |
| Stratified replay | Complete, tested |
| KD/LwF teacher snapshot | Complete, tested |
| Gradient projection (diagonal) | Complete, tested |
| Task boundary / drift detectors | Implemented, component-tested |
| Trainer integration + explicit holdout | Complete, tested |
| Retention/forgetting metrics | Complete, tested |

**Exit evidence:** `tests/unit/test_continual_learning.py`, `tests/integration/test_continual_trainer.py`.

## 5. Phase D — Inference Plane

| Item | Status |
| :--- | :--- |
| Version registry, leases, atomic swap | Complete, tested |
| ZeroDowntimeController | Complete, tested |
| Memory L1/L2/L3, eviction, leases | Complete, tested |
| Backend capability matrix | Complete, tested |
| vLLM control-plane adapter | Implemented, not live |
| Zero-downtime demo | Complete, synthetic |
| GPU scheduler | **Not implemented** |

**Exit evidence:** `tests/integration/test_zero_downtime_runtime.py`, `results/zero_downtime_demo.json`.

## 6. Phase E — Intelligence and Observability

| Item | Status |
| :--- | :--- |
| 8 proposal agents + governance | Complete, tested |
| Proposal store | Complete, tested |
| Digital twin (labelled) | Complete, tested |
| Metrics/logs/tracing/snapshot | Complete, tested |
| Read-only dashboard (10 panels) | Complete, tested |

**Exit evidence:** `tests/unit/test_intelligence.py`, `tests/unit/test_observability_dashboard.py`.

## 7. Phase F — Distributed and Security

| Item | Status |
| :--- | :--- |
| gloo 2-process smoke | Complete, measured |
| Sharded checkpoint + corruption detection | Complete, tested |
| Placement planner (`PLANNED_NOT_EXECUTED`) | Complete, tested |
| Manifests + optional Ed25519 | Complete, tested |
| Model registry approvals/deploy/rollback | Complete, tested |
| Secret scan + SBOM | Complete, tested |
| Multi-node/NCCL | **Blocked** |
| Live vLLM | **Blocked** |

**Exit evidence:** `tests/integration/test_distributed_prereqs.py`, `tests/security/`.

## 8. Phase G — Scientific Validation

| Item | Status |
| :--- | :--- |
| Multi-seed synthetic protocol | Complete, 3 seeds |
| Reproducibility manifest | Complete |
| Negative-result reporting | Complete |
| Real-model validation | **Blocked** |
| GPU validation | **Blocked** |
| Human/linguistic evaluation | **Blocked** |
| Production readiness | **Not claimed** |

**Exit evidence:** `results/BENCHMARK_REPORT.md`, `results/protocol_demo.json`.

## 9. Dependency Order

1. A → B (config, audit, packaging).
2. B → C (genome/lifecycle evidence for training).
3. C → D (trained candidates for promotion).
4. D → E (runtime signals for observability).
5. E → F (security gates on artifacts).
6. F → G (evidence for protocol).

Phases E and F can partially overlap, but G depends on F's provenance and test evidence.

## 10. Current Position

Phases A–E are complete **within the CPU/synthetic scope**. Phase F is partially complete (local gloo, shards and security controls exist; multi-node is blocked). Phase G is partially complete and blocked on external resources. The repository is eligible for a **research release**, not a production release.

## 11. Next Actions (Unblocked)

1. Add a dedicated `EventBus` verification test.
2. Reconcile stale risk/debt entries (R-09, TD-02).
3. Add import-boundary linting.
4. Add deterministic result-file overwrite protection.
5. Expand regression tests for task/drift detectors.
6. Add a cost/compute-matched ablation design.
7. Add a lockfile and container recipe.

## 12. Blocked Actions

These require external resources and must not be marked complete:

- load and evaluate a real pre-trained MoE;
- run CUDA tests and measure VRAM;
- run a live vLLM engine;
- run NCCL across nodes;
- conduct human evaluation;
- claim production readiness.
