# Project Vision — D-MoE 3.0

- **Status:** `SPECIFIED`
- **Scope:** Product and research intent. This document does not assert delivered capability.
- **Implementation:** See `specs/REQUIREMENTS_MATRIX.md` for the actual mapping.
- **Verification:** No executable verification; reviewed against `specs/CONSTITUTION.md`.
- **Limitations:** Vision statements are not evidence. Real-model, GPU, vLLM and multi-node goals are blocked in the reference environment.

---

## 1. Problem

Mixture-of-Experts (MoE) models are usually static artifacts: the expert population, router and weights are frozen at training time. Adapting them to new domains requires full retraining or manual surgery, which risks catastrophic forgetting, silent base-weight drift and service interruption.

D-MoE 3.0 explores a different operating model: a **dynamic MoE research platform** in which experts can be created, mutated, split, merged and retired under evidence gates, while an inference plane continues serving the previously promoted version.

## 2. Vision Statement

> Make expert-topology changes **observable, reversible and evidence-gated**, and make model-version changes possible without stopping inference.

This is deliberately narrower than "autonomous self-improving AI". D-MoE 3.0 is a platform for controlled experiments on those mechanics.

## 3. Design Principles

1. **Evidence before autonomy.** No component promotes, prunes or merges without measured evidence and a policy decision.
2. **Reversibility first.** Every destructive operation has a snapshot, archive or rollback path.
3. **Truthful capability reporting.** Unsupported operations raise; synthetic results stay synthetic.
4. **Plane separation.** Control, Evolution, Inference and Observability planes have explicit contracts.
5. **CPU-first reproducibility.** Every core test must run without CUDA.
6. **No hidden state.** Configuration, audit events, manifests and experiment records are persisted.
7. **Human authority.** High-risk or policy-overridden changes require explicit human approval.

## 4. Target Users

| User | Need | Supported capability |
| :--- | :--- | :--- |
| ML researcher | Test expert-evolution hypotheses with reproducible metrics | Evolution engine, genome registry, multi-seed protocol |
| Platform engineer | Change model versions without dropping in-flight requests | Inference Plane, leases, drain, rollback |
| Security reviewer | Verify artifacts and audit changes | Manifests, Ed25519 option, model registry, event chain |
| Operator | Inspect system state safely | Read-only dashboard, snapshot, Prometheus text |
| Research agent | Propose experiments without mutating production | Proposal-only intelligence agents + governance |

## 5. In Scope

- Strict versioned configuration (schema v3) with migration.
- Expert genome, lineage, artifacts and lifecycle state machine.
- Bounded mutation, evidence-gated split, quarantined pruning, archive/restore.
- Continual learning: online EWC, stratified replay, KD/LwF, gradient projection, forgetting metrics.
- Versioned inference with leases, atomic swap, shadow, rollback and drain.
- Tiered expert memory (L1/L2/L3) with safe eviction.
- Routing strategies, health monitoring and fallback.
- Functional consolidation with Fisher-weighted merge and rollback.
- Provenance manifests, optional signatures, model registry and secret/SBOM scanning.
- Metrics, structured logs, tracing, snapshot and a read-only dashboard.
- 2-process gloo smoke and sharded checkpoint reassembly.
- Proposal-only agents and a labelled digital twin.
- Multi-seed synthetic protocol with reproducibility manifests.

## 6. Out of Scope (Explicit)

- Claiming real-model quality without a real checkpoint and evaluation.
- GPU performance, VRAM safety or CUDA graph hot-swap claims.
- Live vLLM production serving.
- Multi-node training or expert-parallel execution claims.
- Human/linguistic evaluation.
- Production certification or SLA guarantees.
- Autonomous production mutation without human authorization.

## 7. Success Criteria (Research)

| ID | Criterion | Current status |
| :--- | :--- | :--- |
| V-01 | 100% of core tests pass on CPU | Met: 169 passed, 2 CUDA tests skipped |
| V-02 | Zero-downtime swap demonstrated with synthetic model | Met: over 100 requests during training, promotion PASS, rollback OK |
| V-03 | All promoted artifacts are hash-verified | Met in tests; production use not exercised |
| V-04 | Real-model specialization gain demonstrated | **Not met / blocked** |
| V-05 | GPU path validated | **Not met / blocked** |
| V-06 | Multi-node execution validated | **Not met / blocked** |

## 8. Non-Goals and Anti-Claims

D-MoE 3.0 must not be described as:

- "production-ready";
- "real-model validated";
- "GPU-validated";
- "vLLM-integrated and tested live";
- "multi-node";
- "state-of-the-art" or "improves MoE quality".

## 9. Status

`SPECIFIED`. The vision is implemented only to the extent shown in `REQUIREMENTS_MATRIX.md`. Items V-04..V-06 remain blocked by missing external resources, not by missing documentation.
