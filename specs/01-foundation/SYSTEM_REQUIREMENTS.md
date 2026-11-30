# System Requirements — D-MoE 3.0

- **Status:** `SPECIFIED` with implementation status per requirement in `specs/REQUIREMENTS_MATRIX.md`.
- **Scope:** Functional requirements and externally observable contracts.
- **Implementation roots:** `dynamic_moe_system/`, `benchmarks/`, `experiments/`.
- **Verification:** `pytest tests/ -q`; specific commands per section.
- **Limitations:** Requirements marked BLOCKED require real checkpoints, CUDA, vLLM or multiple nodes.

---

## 1. Requirement Format

Each requirement has an ID, a contract, an implementation path and a verification path. `REQ-001..REQ-050` are tracked in `specs/REQUIREMENTS_MATRIX.md`. This document groups them by subsystem and states the observable behavior.

Status vocabulary:

| Status | Meaning |
| :--- | :--- |
| `SPECIFIED` | Documented, not implemented |
| `IMPLEMENTED` | Code exists, no dedicated regression test |
| `TESTED` | Automated tests pass |
| `VERIFIED` | Tests plus an executed end-to-end demonstration in this workspace |
| `BLOCKED` | Requires unavailable external resource |

## 2. Configuration and Control Plane

### REQ-001 — Strict configuration
The system shall reject unknown keys, out-of-range values and invalid cross-field combinations, and shall migrate schema v1/v2 documents to v3 explicitly.

- Implementation: `dynamic_moe_system/config.py`
- Contract: `MoESystemConfig.from_dict`, `load_json`, `save_json`, `migrate_config`
- Verification: `pytest tests/unit/test_config_strict.py -q`
- Status: `VERIFIED`

### REQ-002 — Atomic configuration persistence
Saving configuration shall write a temporary file and `os.replace` it, never truncating the target on failure.

- Implementation: `MoESystemConfig.save_json`
- Verification: covered by config tests and code inspection
- Status: `IMPLEMENTED`

### REQ-003 — Hash-chained audit events
Every structural, lifecycle or promotion operation shall publish an immutable event with `previous_hash` and `event_hash`.

- Implementation: `dynamic_moe_system/core/events.py`
- Contract: `EventBus.publish`, `EventBus.verify_chain`
- Verification: no dedicated test; used by genome/runtime/evolution
- Status: `IMPLEMENTED`

### REQ-004 — Evidence-gated promotion
Promotion shall require declared evidence: tests, holdout validation, manifest, quality/loss bounds and security status.

- Implementation: `dynamic_moe_system/core/policies.py`
- Contract: `PromotionPolicy.evaluate`, `PromotionEvidence`, `GateResult`
- Verification: `pytest tests/integration/test_zero_downtime_runtime.py -q`
- Status: `VERIFIED` (policy behavior), with the demo using a relaxed policy

## 3. Expert Genome and Evolution

### REQ-005 — Expert genome schema
Each expert shall have a typed genome with lineage, artifacts, evaluations, mutations and lifecycle state.

- Implementation: `dynamic_moe_system/expert_genome/models.py`
- Verification: `pytest tests/unit/test_expert_genome.py -q`
- Status: `VERIFIED`

### REQ-006 — Artifact integrity
Expert weights shall be stored in safetensors with SHA-256, byte size and tensor count, and verified before load/promotion.

- Implementation: `dynamic_moe_system/expert_genome/artifacts.py`
- Verification: `pytest tests/unit/test_expert_genome.py -q`
- Status: `VERIFIED`

### REQ-007 — Atomic registry with revisions and rollback
The genome registry shall persist atomically, retain bounded revisions and support rollback.

- Implementation: `dynamic_moe_system/expert_genome/registry.py`
- Verification: `tests/unit/test_expert_genome.py::test_registry_persists_revisions_and_rollback`
- Status: `VERIFIED`

### REQ-008 — Lineage integrity
The lineage graph shall reject unknown parents, cycles and self-parenting.

- Implementation: `dynamic_moe_system/expert_genome/lineage.py`, `models.py`
- Verification: `tests/unit/test_expert_genome.py::test_lineage_detects_unknown_parents_and_cycles`
- Status: `VERIFIED`

### REQ-009 — Lifecycle gates
An expert shall not reach `APPROVED` or `ACTIVE` without a passing evaluation and verified artifact.

- Implementation: `dynamic_moe_system/expert_genome/manager.py`
- Verification: `tests/unit/test_expert_genome.py::test_promotion_requires_passing_evaluation`
- Status: `VERIFIED`

### REQ-010 — Bounded, reversible mutation
Mutation shall enforce a maximum relative delta and restore exact prior tensors on failure or revert.

- Implementation: `dynamic_moe_system/evolution/mutate.py`
- Verification: `tests/unit/test_evolution_operations.py`
- Status: `VERIFIED`

### REQ-011 — Evidence-gated split
A split shall require router activation separation, candidate clone, measured gain and retention, and shall roll back on rejection.

- Implementation: `dynamic_moe_system/evolution/split.py`
- Verification: `tests/unit/test_evolution_operations.py`
- Status: `VERIFIED`

### REQ-012 — Quarantined pruning and restore
Pruning shall require multi-factor utility below threshold for N persistent cycles, archive before removal and support functional restore.

- Implementation: `dynamic_moe_system/evolution/prune.py`
- Verification: `tests/unit/test_evolution_operations.py`
- Status: `VERIFIED`

### REQ-013 — Strategy selection
The evolution engine shall select among strategies using UCB/epsilon-greedy/greedy and shall never trade quality for throughput.

- Implementation: `dynamic_moe_system/evolution/meta.py`, `engine.py`
- Verification: `tests/unit/test_evolution_operations.py`
- Status: `VERIFIED`

## 4. Continual Learning

### REQ-014 — Online EWC
The engine shall compute Fisher information, support online Fisher merge/decay and produce a non-negative EWC penalty.

- Implementation: `dynamic_moe_system/continual_learning/ewc.py`
- Verification: `tests/unit/test_continual_learning.py`
- Status: `VERIFIED`

### REQ-015 — Stratified replay
Replay shall be deduplicated, domain-balanced, bounded by capacity/bytes and persistable.

- Implementation: `dynamic_moe_system/continual_learning/replay.py`
- Verification: `tests/unit/test_continual_learning.py`
- Status: `VERIFIED`

### REQ-016 — Distillation and LwF
The engine shall snapshot a teacher model and support KD/LwF losses with configurable temperature and alpha.

- Implementation: `dynamic_moe_system/continual_learning/engine.py`, `forgetting.py`
- Verification: `tests/unit/test_continual_learning.py`
- Status: `VERIFIED`

### REQ-017 — Gradient projection
The engine shall provide a diagonal gradient projection approximation, disabled by default.

- Implementation: `dynamic_moe_system/continual_learning/engine.py` (`project_gradients`)
- Verification: `tests/unit/test_continual_learning.py::test_engine_combines_components`
- Status: `VERIFIED` (approximation, not full orthogonal projection)

### REQ-018 — Task boundary and drift detection
The engine shall expose loss-window boundary detection and feature-distribution drift detection.

- Implementation: `dynamic_moe_system/continual_learning/engine.py`
- Verification: component tests; no dedicated detector test file
- Status: `IMPLEMENTED`

### REQ-019 — Trainer validation separation
Training shall use only an explicit validation dataset and shall never reuse training samples as validation; leakage shall block training.

- Implementation: `dynamic_moe_system/autonomous_trainer.py`
- Verification: `pytest tests/integration/test_continual_trainer.py -q`
- Status: `VERIFIED`

### REQ-020 — Retention/forgetting reporting
The engine shall compute per-task retention and forgetting from recorded losses.

- Implementation: `continual_learning/forgetting.py`, `engine.py`
- Verification: `tests/unit/test_continual_learning.py::test_forgetting_metrics_are_deterministic`
- Status: `VERIFIED`

## 5. Inference Plane and Runtime

### REQ-021 — Version registry and leases
Inference shall acquire versioned leases; a leased version shall not be archived or pruned.

- Implementation: `dynamic_moe_system/runtime/inference.py`, `versions.py`
- Verification: `tests/integration/test_zero_downtime_runtime.py`
- Status: `VERIFIED`

### REQ-022 — Atomic promotion and rollback
Promotion shall verify the candidate fingerprint, swap the active pointer atomically and retain the previous version for rollback.

- Implementation: `runtime/inference.py`, `runtime/controller.py`
- Verification: `tests/integration/test_zero_downtime_runtime.py`
- Status: `VERIFIED` in-process, synthetic model

### REQ-023 — Shadow comparison
Shadow execution shall run candidate and active versions and shall never change the active version.

- Implementation: `runtime/inference.py`, `controller.py`
- Verification: `tests/integration/test_zero_downtime_runtime.py::test_shadow_comparison_never_changes_active`
- Status: `VERIFIED`

### REQ-024 — Drain and zero-downtime training
Training shall not hold a global inference lock; in-flight requests shall complete on their leased version.

- Implementation: `runtime/inference.py`, `runtime/controller.py`
- Verification: `experiments/zero_downtime_demo.py`; over 100 requests served
- Status: `SYNTHETICALLY_VALIDATED`

### REQ-025 — Tiered memory
Expert memory shall persist L3 safetensors and manage L1/L2 with LRU/LFU/hybrid eviction, leases and pressure rejection.

- Implementation: `runtime/memory.py`
- Verification: `pytest tests/unit/test_memory_manager.py -q`
- Status: `VERIFIED`

### REQ-026 — Truthful backend capabilities
Backend capabilities shall be explicit; unsupported operations shall raise, and vLLM shall never be faked.

- Implementation: `runtime/backends.py`, `runtime/vllm_adapter.py`
- Verification: `pytest tests/unit/test_backends_security.py -q`
- Status: `VERIFIED`

### REQ-027 — Live vLLM serving
A live vLLM engine shall be constructed, promoted and queried.

- Implementation: control-plane adapter only
- Verification: not possible; vLLM not installed
- Status: `BLOCKED`

### REQ-028 — CUDA execution
CUDA hardware shall report truthfully and inference leases shall work on CUDA.

- Implementation: `hardware.py`, `runtime/inference.py`
- Verification: `tests/gpu/test_cuda_contract.py` (skipped: no CUDA)
- Status: `BLOCKED`

## 6. Routing and Consolidation

### REQ-029 — Routing strategies
Top-k, hierarchical, load-aware, confidence-aware, domain-aware and multi-objective adaptive routing shall produce normalized decisions.

- Implementation: `dynamic_moe_system/routing/strategies.py`
- Verification: `pytest tests/unit/test_routing_strategies.py -q`
- Status: `VERIFIED`

### REQ-030 — Routing health and fallback
A health monitor shall detect collapse/saturation and provide a fallback route.

- Implementation: `routing/strategies.py`
- Verification: `tests/unit/test_routing_strategies.py::test_health_monitor_detects_collapse_and_fallback`
- Status: `VERIFIED`

### REQ-031 — Functional consolidation
Consolidation shall use activation/functional signatures, Fisher-weighted merge, validation and rollback.

- Implementation: `consolidation/strategies.py`
- Verification: `pytest tests/unit/test_consolidation_strategies.py -q`
- Status: `VERIFIED`

## 7. Security and Provenance

### REQ-032 — Artifact manifests
Manifests shall hash every file with SHA-256 and verify tampering.

- Implementation: `security/provenance.py`
- Verification: `pytest tests/security/test_provenance_registry.py -q`
- Status: `VERIFIED`

### REQ-033 — Optional Ed25519 signatures
Signatures shall be optional; status shall distinguish unsigned from valid/invalid.

- Implementation: `security/provenance.py`
- Verification: `test_manifest_signature_is_optional_and_explicit`
- Status: `VERIFIED`

### REQ-034 — Model registry
Registry shall require manifest, tests and clean security evidence for approval, and support deploy/rollback.

- Implementation: `security/model_registry.py`
- Verification: `pytest tests/security/test_provenance_registry.py -q`
- Status: `VERIFIED`

### REQ-035 — Checkpoint path and deserialization safety
Only allowed roots, safe suffixes, safetensors and `weights_only=True` shall be accepted.

- Implementation: `security/paths.py`
- Verification: `pytest tests/security/test_checkpoint_security.py -q`
- Status: `VERIFIED`

### REQ-036 — Secret scan and SBOM
The scanner shall detect common secret patterns and generate a dependency inventory/SBOM.

- Implementation: `security/scanner.py`
- Verification: `tests/unit/test_backends_security.py::test_secret_scanner_and_sbom`
- Status: `VERIFIED`

## 8. Observability

### REQ-037 — Metrics
Counters, gauges and histograms shall expose snapshots and Prometheus text with percentiles.

- Implementation: `observability/telemetry.py`
- Verification: `tests/unit/test_observability_dashboard.py`
- Status: `VERIFIED`

### REQ-038 — Structured logging and redaction
Logs shall be structured JSON-compatible records with secret redaction.

- Implementation: `observability/telemetry.py`
- Verification: `test_structured_logger_redacts_secrets`
- Status: `VERIFIED`

### REQ-039 — Tracing and snapshot
Nested spans and a system snapshot shall be produced.

- Implementation: `observability/telemetry.py`, `snapshot.py`
- Verification: `test_tracer_records_nested_spans`, `test_snapshot_contains_required_sections`
- Status: `VERIFIED`

### REQ-040 — Read-only dashboard
The dashboard shall serve static UI and JSON snapshots, reject writes and set CSP/security headers.

- Implementation: `dashboard/server.py`, `dashboard/static/`
- Verification: `test_dashboard_serves_ui_api_and_security_headers`
- Status: `VERIFIED` (10 panels: overview, topology, lifecycle, evolution, continual, routing, memory, models, security, observability)

## 9. Distributed and Intelligence

### REQ-041 — Local gloo smoke
Two processes shall initialize gloo and agree on an all-reduce.

- Implementation: `distributed/process_group.py`, `distributed/smoke.py`
- Verification: `pytest tests/integration/test_distributed_prereqs.py -q` and direct run
- Status: `VERIFIED` (2 local processes)

### REQ-042 — Sharded checkpoint integrity
Sharded safetensors shall reassemble exactly and detect corruption.

- Implementation: `distributed/checkpoint_shard.py`
- Verification: `tests/integration/test_distributed_prereqs.py`
- Status: `VERIFIED`

### REQ-043 — Placement planning
The planner shall balance experts and never lose an expert, while declaring `PLANNED_NOT_EXECUTED`.

- Implementation: `distributed/expert_placement.py`
- Verification: `test_placement_plan_balances_and_never_loses_experts`
- Status: `VERIFIED` (planning only)

### REQ-044 — Proposal-only agents
Eight research agents plus governance shall propose experiments and block forbidden production mutations.

- Implementation: `intelligence/agents.py`
- Verification: `pytest tests/unit/test_intelligence.py -q`
- Status: `VERIFIED`

### REQ-045 — Labelled digital twin
Twin outputs shall be labelled `SIMULATED`/`ESTIMATED` and shall not claim quality.

- Implementation: `intelligence/digital_twin.py`
- Verification: `test_digital_twin_is_labelled_and_does_not_claim_quality`
- Status: `VERIFIED`

### REQ-046 — Runtime MoE discovery
Discovery shall inspect actual module structure and report limits without claiming unsupported capabilities.

- Implementation: `model_integration/discovery.py`
- Verification: `tests/unit/test_model_discovery.py`
- Status: `VERIFIED`

## 10. Validation and Reproducibility

### REQ-047 — Multi-seed protocol
Protocol shall record seeds, code version, hardware, dataset hashes, measured metrics and 95% intervals, and reject unmeasured data.

- Implementation: `benchmarks/protocol.py`
- Verification: `pytest tests/scientific/test_protocol.py -q`; `python -m experiments.protocol_demo`
- Status: `VERIFIED` (synthetic only)

### REQ-048 — Zero-downtime evidence
A demo shall show requests served during training, unchanged active fingerprint, promotion and rollback.

- Implementation: `experiments/zero_downtime_demo.py`
- Verification: `python -m experiments.zero_downtime_demo`
- Status: `SYNTHETICALLY_VALIDATED`

### REQ-049 — Real-model validation
A real pre-trained MoE checkpoint shall be loaded and evaluated on held-out data.

- Implementation: loader supports it structurally
- Verification: impossible without a checkpoint
- Status: `BLOCKED`

### REQ-050 — Production/multi-node validation
GPU, live vLLM and multi-node execution shall be validated.

- Implementation: partial adapters/planners only
- Verification: impossible in this environment
- Status: `BLOCKED`

## 11. Global Constraints

- No feature may claim real-model, GPU, vLLM-live, multi-node or production validation without matching evidence.
- Synthetic outputs must carry `SYNTHETICALLY_VALIDATED`.
- Any promotion must cite a `GateResult` and, where applicable, a manifest and approval.
- Any external input (checkpoint, dataset, config, path) must be validated at the boundary.

## 12. Verification Command

```bash
pytest tests/ -q
```

Expected in the reference environment: `169 passed, 2 skipped`.
