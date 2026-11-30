# D-MoE 3.0 — Task Breakdown

- **Status:** `ACTIVE` (Phase F/G partial; production blocked)
- **Scope:** Phase summary and legacy backlog traceability.
- **Implementation:** `.factory/TASKS.md` (historical D-MoE 2.0) and `specs/REQUIREMENTS_MATRIX.md` (3.0).
- **Verification:** `pytest tests/ -q` (169 passed, 2 skipped).
- **Limitations:** The 3.0 phase is complete only for executable CPU/offline evidence; real-model/GPU/vLLM/multi-node work remains blocked.

The atomic execution backlog lives in [`.factory/TASKS.md`](../.factory/TASKS.md). It records the completed D-MoE 2.0 baseline (28/28) plus the D-MoE 3.0 phase (TASK-029..TASK-046). Detailed traceability lives in [`specs/REQUIREMENTS_MATRIX.md`](REQUIREMENTS_MATRIX.md).

## Summary by Phase

| Phase | Scope | Status | Tasks / evidence |
| :--- | :--- | :--- | :--- |
| A | Foundation, audit, config, packaging | `[x]` | `.factory/TASKS.md` TASK-001..003; config tests |
| B | Genome, lifecycle, evolution, consolidation | `[x]` | Genome/evolution/consolidation tests |
| C | Continual learning + holdout integration | `[x]` | Continual unit + integration tests |
| D | Inference Plane, memory, backends, demo | `[x]` synthetic | Runtime tests + zero-downtime demo |
| E | Agents, observability, dashboard | `[x]` | Intelligence + dashboard tests |
| F | gloo smoke, shards, security | `[~]` partial | Distributed + security tests; multi-node blocked |
| G | Scientific protocol, release criteria | `[~]` synthetic | Protocol report; real model/GPU blocked |

## Legacy Baseline (`.factory/TASKS.md`)

| Task | Description | Status |
| :--- | :--- | :--- |
| TASK-001 | Repository/audit/dependency baseline | `[x]` |
| TASK-002 | pyproject + CI | `[x]` |
| TASK-003 | `.factory` state files | `[x]` |
| TASK-004 | Synthetic vs real model modes | `[x]` |
| TASK-005 | Teacher separation | `[x]` |
| TASK-006 | Measured ablation | `[x]` |
| TASK-007 | Validation states | `[x]` |
| TASK-008 | Versioned datasets/splits | `[x]` |
| TASK-009 | Tri-state feedback | `[x]` |
| TASK-010 | Evidence-based ExperienceRecord | `[x]` |
| TASK-011 | Tokenization/loss/hooks | `[x]` |
| TASK-012 | Router persistence round-trip | `[x]` |
| TASK-013 | Atomic all-layer surgery | `[x]` |
| TASK-014 | Exact integrity fingerprint | `[x]` |
| TASK-015 | Hardened ExperienceBuffer | `[x]` |
| TASK-016 | Neurogenesis | `[x]` |
| TASK-017 | Continual learning | `[x]` |
| TASK-018 | Adaptive routing | `[x]` |
| TASK-019 | Expert lifecycle | `[x]` |
| TASK-020 | Consolidation safety | `[x]` |
| TASK-021 | Execution planner | `[x]` |
| TASK-022 | Capability registry | `[x]` |
| TASK-023 | Experiment registry/metrics | `[x]` |
| TASK-024 | Security hardening | `[x]` |
| TASK-025 | Full verification | `[x]` |
| TASK-026 | Security audit sign-off | `[x]` |
| TASK-027 | Documentation | `[x]` |
| TASK-028 | Final report | `[x]` |

> Note: `[x]` above reflects the historical D-MoE 2.0 backlog. It does not imply D-MoE 3.0 production readiness.

## D-MoE 3.0 Work Items

| ID | Work item | Status | Verification |
| :--- | :--- | :--- | :--- |
| D3-01 | Strict schema v3 + migration | `[x]` | `pytest tests/unit/test_config_strict.py -q` |
| D3-02 | Hash-chained EventBus + local anchor | `[x]` | `tests/unit/test_observability_dashboard.py::test_audit_chain_detects_tail_truncation` |
| D3-03 | Expert genome + artifacts + registry | `[x]` | `pytest tests/unit/test_expert_genome.py -q` |
| D3-04 | Lifecycle gates | `[x]` | same |
| D3-05 | Bounded mutation/split/prune | `[x]` | `pytest tests/unit/test_evolution_operations.py -q` |
| D3-06 | Continual engine integration | `[x]` | `pytest tests/unit/test_continual_learning.py tests/integration/test_continual_trainer.py -q` |
| D3-07 | Inference Plane leases/swap/rollback | `[x]` | `pytest tests/integration/test_zero_downtime_runtime.py -q` |
| D3-08 | Tiered memory manager | `[x]` | `pytest tests/unit/test_memory_manager.py -q` |
| D3-09 | Routing strategies + health | `[x]` | `pytest tests/unit/test_routing_strategies.py -q` |
| D3-10 | Functional consolidation | `[x]` | `pytest tests/unit/test_consolidation_strategies.py -q` |
| D3-11 | Provenance + registry + scanner | `[x]` | `pytest tests/security -q` |
| D3-12 | Observability + dashboard | `[x]` | `pytest tests/unit/test_observability_dashboard.py -q` |
| D3-13 | gloo smoke + shards + placement | `[x]` | `pytest tests/integration/test_distributed_prereqs.py -q` |
| D3-14 | Proposal agents + governance + twin | `[x]` | `pytest tests/unit/test_intelligence.py -q` |
| D3-15 | Multi-seed synthetic protocol | `[x]` | `python -m experiments.protocol_demo` |
| D3-16 | Zero-downtime synthetic demo | `[x]` | `python -m experiments.zero_downtime_demo` |
| D3-17 | Real-model validation | `[ ]` BLOCKED | no checkpoint |
| D3-18 | GPU/CUDA validation | `[ ]` BLOCKED | no CUDA; 2 tests skipped |
| D3-19 | Live vLLM validation | `[ ]` BLOCKED | vLLM not installed |
| D3-20 | Multi-node/NCCL validation | `[ ]` BLOCKED | no cluster |
| D3-21 | Human/linguistic evaluation | `[ ]` BLOCKED | no reviewers |
| D3-22 | Dedicated EventBus test | `[x]` | truncation/anchor test |
| D3-23 | Reconcile stale R-09/TD-02 | `[x]` | `TECHNICAL_DEBT.md`, `RISK_REGISTER.md` updated |

## Definition of Done per Task

- Acceptance test passes.
- No placeholder/TODO in production paths.
- Documentation updated with limitations.
- No regression in the existing suite.
- Failure diagnostics recorded.
- Synthetic evidence remains labelled synthetic.
- No production claim is made without the required evidence.

## Verification

```bash
pytest tests/ -q
# 169 passed, 2 skipped
```
