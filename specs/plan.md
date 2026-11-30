# D-MoE 3.0 — Implementation Plan

- **Status:** `ACTIVE` (research scope; production blocked)
- **Scope:** Phases A–G, dependencies and exit evidence.
- **Implementation:** Repository as of 2026-11-30.
- **Verification:** `pytest tests/ -q` (169 passed, 2 skipped) and phase commands.
- **Limitations:** Real-model, GPU, live vLLM, multi-node and human evidence are absent.

## Objective

Extend the D-MoE 2.0 prototype into a research platform with evidence-gated expert evolution, integrated continual learning, a leased Inference Plane and a truthful observability layer, while preserving the project's honesty rules.

## Constraints

- CPU-only reference environment; no CUDA.
- No external pre-trained checkpoint available.
- No live vLLM engine.
- No multi-node cluster.
- No destructive git operations.
- No fabricated metrics or invented benchmark results.
- Synthetic outputs capped at `SYNTHETICALLY_VALIDATED`.
- Preserve existing valid functionality and feature specs.

## Phase Overview

| Phase | Scope | Status | Exit evidence |
| :--- | :--- | :--- | :--- |
| **A** | Foundation, audit, strict config, packaging | `COMPLETE` | `specs/00-audit/*`, `tests/unit/test_config_strict.py`, `pyproject.toml` |
| **B** | Expert Genome, lifecycle, evolution, consolidation | `COMPLETE` | `tests/unit/test_expert_genome.py`, `test_evolution_operations.py`, `test_consolidation_strategies.py` |
| **C** | Continual learning: EWC, replay, KD/LwF, holdout | `COMPLETE` | `tests/unit/test_continual_learning.py`, `tests/integration/test_continual_trainer.py` |
| **D** | Inference Plane: leases, swap, memory, backends | `COMPLETE (SYNTHETIC)` | `tests/integration/test_zero_downtime_runtime.py`, `results/zero_downtime_demo.json` |
| **E** | Intelligence agents, governance, observability, dashboard | `COMPLETE` | `tests/unit/test_intelligence.py`, `test_observability_dashboard.py` |
| **F** | Distributed smoke, sharded checkpoints, security | `PARTIAL` | `tests/integration/test_distributed_prereqs.py`, `tests/security/` |
| **G** | Scientific protocol, multi-seed, release criteria | `PARTIAL (SYNTHETIC)` | `results/BENCHMARK_REPORT.md`, `results/protocol_demo.json` |

## Phase Detail

### Phase A — Foundation

- Audit P0 defects and record them with evidence.
- Introduce strict Pydantic v2 configuration, schema v3 and migration.
- Make packaging and CI reproducible.
- Establish ADRs and the spec tree.

**Not in scope:** performance tuning, real-model loading.

### Phase B — Core Engine

- Expert genome, artifact store, atomic registry, lineage.
- Lifecycle states and promotion gates.
- Bounded mutation, evidence-gated split, quarantined pruning.
- Bandit strategy selection.
- Functional consolidation with rollback.

**Not in scope:** learned architecture search, real-model evolution benchmark.

### Phase C — Continual Learning

- Online EWC, replay, KD/LwF, gradient projection.
- Trainer integration with explicit holdout and leakage check.
- Retention/forgetting reporting.

**Not in scope:** long-horizon real-task forgetting study.

### Phase D — Inference Plane

- Version registry, leases, atomic swap, rollback, drain, shadow.
- Tiered expert memory with safe eviction.
- Truthful backend capability matrix.
- Optional vLLM control plane.
- Zero-downtime synthetic demo.

**Not in scope:** GPU scheduler, live vLLM, multi-process inference.

### Phase E — Intelligence and Observability

- Proposal-only agents and governance.
- Digital twin labelled simulated/estimated.
- Metrics, logs, traces, snapshot.
- Read-only dashboard with CSP.

**Not in scope:** autonomous proposal execution, LLM agents, auth.

### Phase F — Distributed and Security

- 2-process gloo smoke.
- Sharded checkpoint reassembly and corruption detection.
- Placement planning (`PLANNED_NOT_EXECUTED`).
- Manifests, optional Ed25519, model registry, secret scan/SBOM.

**Not in scope:** NCCL, multi-node, expert-parallel execution.

### Phase G — Scientific Validation

- Three-seed synthetic protocol with reproducibility manifest.
- Negative result reported: no specialization gain.
- Release criteria separating research from production.

**Not in scope:** real checkpoint evaluation, GPU benchmark, human evaluation, production certification.

## Non-Goals

- Claiming `PRODUCTION_READY`.
- Claiming real-model, GPU, vLLM-live or multi-node validation.
- Downloading external checkpoints automatically.
- Human/linguistic quality evaluation.
- Billion-parameter training.

## Measured Evidence Summary

| Evidence | Value |
| :--- | :--- |
| Test suite | 169 passed, 0 failed, 2 skipped |
| Zero-downtime demo | over 100 requests, promotion PASS, rollback OK |
| Multi-seed full D-MoE gain | −0.001081 ± 0.006129 (no gain) |
| gloo smoke | 2 processes, value 3.0, ok true |

## Reproduction Order

1. `pip install -e ".[dev]"`
2. `ruff check dynamic_moe_system benchmarks experiments tests`
3. `mypy <scoped typed core> --ignore-missing-imports`
4. `pytest tests/ -q`
5. `python -m experiments.zero_downtime_demo`
6. `python -m experiments.protocol_demo`
7. `python -m dynamic_moe_system.distributed.smoke --world-size 2`

## Current Decision

`RESEARCH_RELEASE` is eligible. `PRODUCTION_READY` is not claimed. Phase G remains blocked on real-model, GPU, vLLM, multi-node and human-review evidence.
