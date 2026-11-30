# Requirements Matrix — D-MoE 3.0

- **Status:** `ACTIVE`
- **Scope:** Traceability from requirement to specification, implementation, test and status.
- **Verification:** Commands per row; full suite `pytest tests/ -q` (169 passed, 2 skipped).
- **Limitations:** `VERIFIED` means implementation plus automated test (and measured run where applicable) in this workspace. It does not mean production-ready.

---

## 1. Status Definitions

| Status | Meaning |
| :--- | :--- |
| `NOT_STARTED` | No implementation |
| `SPECIFIED` | Documented only |
| `IMPLEMENTED` | Code exists; no dedicated regression test |
| `TESTED` | Implementation with passing automated tests |
| `VERIFIED` | Implementation + passing automated test in this workspace (plus an end-to-end run where applicable) |
| `BLOCKED` | Requires unavailable external resource |

A synthetic demonstration is still `VERIFIED` for mechanics but explicitly labelled **synthetic** in Notes.

## 2. Matrix

| REQ | Requirement | Spec doc | Implementation | Test path | Status | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| REQ-001 | Strict config rejects unknown keys | `01-foundation/SYSTEM_REQUIREMENTS.md` | `dynamic_moe_system/config.py` | `tests/unit/test_config_strict.py` | `VERIFIED` | CPU |
| REQ-002 | Atomic config persistence | `01-foundation/SYSTEM_REQUIREMENTS.md` | `config.py` (`save_json`) | `tests/unit/test_config_strict.py` (indirect) | `IMPLEMENTED` | No failure-injection test |
| REQ-003 | Hash-chained audit events | `02-architecture/ADR/ADR-002.md` | `core/events.py` | `tests/unit/test_observability_dashboard.py::test_audit_chain_detects_tail_truncation` | `VERIFIED` | Anchor detects tail truncation; HMAC optional |
| REQ-004 | Evidence-gated promotion | `02-architecture/ADR/ADR-004.md` | `core/policies.py` | `tests/integration/test_zero_downtime_runtime.py` | `VERIFIED` | Demo uses relaxed policy |
| REQ-005 | Expert genome schema | `03-core-engine/EXPERT_GENOME.md` | `expert_genome/models.py` | `tests/unit/test_expert_genome.py` | `VERIFIED` | |
| REQ-006 | Artifact SHA-256 integrity | `03-core-engine/EXPERT_GENOME.md` | `expert_genome/artifacts.py` | `tests/unit/test_expert_genome.py` | `VERIFIED` | |
| REQ-007 | Registry revisions + rollback | `03-core-engine/EXPERT_GENOME.md` | `expert_genome/registry.py` | `test_registry_persists_revisions_and_rollback` | `VERIFIED` | |
| REQ-008 | Lineage cycle/unknown-parent rejection | `03-core-engine/EXPERT_GENOME.md` | `expert_genome/lineage.py` | `test_lineage_detects_unknown_parents_and_cycles` | `VERIFIED` | |
| REQ-009 | Expert promotion gates | `02-architecture/EXPERT_LIFECYCLE.md` | `expert_genome/manager.py` | `test_promotion_requires_passing_evaluation` | `VERIFIED` | |
| REQ-010 | Bounded, exact-revert mutation | `03-core-engine/NEURAL_EVOLUTION.md` | `evolution/mutate.py` | `tests/unit/test_evolution_operations.py` | `VERIFIED` | |
| REQ-011 | Evidence-gated split + rollback | `03-core-engine/NEURAL_EVOLUTION.md` | `evolution/split.py` | `test_split_rejects_without_evidence_and_accepts_forced_candidate` | `VERIFIED` | |
| REQ-012 | Quarantined prune + restore | `03-core-engine/EXPERT_PRUNING.md` | `evolution/prune.py` | `test_prune_requires_quarantine_and_is_restorable` | `VERIFIED` | Functional, not bit-identical routing |
| REQ-013 | Bandit strategy selection | `06-intelligence/META_LEARNING.md` | `evolution/meta.py`, `evolution/engine.py` | `test_meta_learner_explores_then_exploits` | `VERIFIED` | Not neural meta-learning |
| REQ-014 | Online EWC | `04-learning/EWC.md` | `continual_learning/ewc.py` | `tests/unit/test_continual_learning.py` | `VERIFIED` | Diagonal Fisher |
| REQ-015 | Stratified replay | `04-learning/REPLAY_MEMORY.md` | `continual_learning/replay.py` | `test_replay_is_deduplicated_balanced_and_bounded` | `VERIFIED` | |
| REQ-016 | KD / LwF | `04-learning/KNOWLEDGE_DISTILLATION.md` | `continual_learning/engine.py` | `test_distillation_loss_properties` | `VERIFIED` | |
| REQ-017 | Gradient projection | `04-learning/CONTINUAL_LEARNING.md` | `continual_learning/engine.py` | `test_engine_combines_components` | `VERIFIED` | Diagonal approximation |
| REQ-018 | Task boundary / drift detection | `04-learning/CONTINUAL_LEARNING.md` | `continual_learning/engine.py` | component tests only | `IMPLEMENTED` | No dedicated detector test |
| REQ-019 | Trainer holdout separation | `04-learning/CONTINUAL_LEARNING.md` | `autonomous_trainer.py` | `tests/integration/test_continual_trainer.py` | `VERIFIED` | |
| REQ-020 | Retention / forgetting metrics | `04-learning/CATASTROPHIC_FORGETTING.md` | `continual_learning/forgetting.py` | `test_forgetting_metrics_are_deterministic` | `VERIFIED` | |
| REQ-021 | Version leases | `05-runtime/ZERO_DOWNTIME_RUNTIME.md` | `runtime/inference.py` | `tests/integration/test_zero_downtime_runtime.py` | `VERIFIED` | |
| REQ-022 | Atomic promotion/rollback | `05-runtime/ZERO_DOWNTIME_RUNTIME.md` | `runtime/inference.py`, `runtime/controller.py` | `test_inference_continues_while_candidate_trains_and_old_lease_drains` | `VERIFIED` | Synthetic |
| REQ-023 | Shadow comparison | `02-architecture/RUNTIME_ARCHITECTURE.md` | `runtime/inference.py` | `test_shadow_comparison_never_changes_active` | `VERIFIED` | |
| REQ-024 | Drain / no global inference lock | `05-runtime/ZERO_DOWNTIME_RUNTIME.md` | `runtime/inference.py`, `runtime/controller.py` | `experiments/zero_downtime_demo.py` | `VERIFIED` | over 100 requests; synthetic |
| REQ-025 | L1/L2/L3 memory + eviction | `05-runtime/MEMORY_MANAGER.md` | `runtime/memory.py` | `tests/unit/test_memory_manager.py` | `VERIFIED` | |
| REQ-026 | Truthful backend matrix | `05-runtime/VLLM_INTEGRATION.md` | `runtime/backends.py` | `tests/unit/test_backends_security.py` | `VERIFIED` | CPU only |
| REQ-027 | Live vLLM execution | `05-runtime/VLLM_INTEGRATION.md` | `runtime/vllm_adapter.py` (control plane) | guard test only | `BLOCKED` | vLLM not installed |
| REQ-028 | CUDA execution | `05-runtime/GPU_SCHEDULER.md` | `hardware.py`, `runtime/inference.py` | `tests/gpu/test_cuda_contract.py` | `BLOCKED` | 2 tests skipped |
| REQ-029 | Routing strategies | `03-core-engine/EXPERT_ROUTING.md` | `routing/strategies.py` | `tests/unit/test_routing_strategies.py` | `VERIFIED` | |
| REQ-030 | Routing health/fallback | `03-core-engine/EXPERT_ROUTING.md` | `routing/strategies.py` | `test_health_monitor_detects_collapse_and_fallback` | `VERIFIED` | |
| REQ-031 | Functional consolidation + rollback | `03-core-engine/EXPERT_CONSOLIDATION.md` | `consolidation/strategies.py` | `tests/unit/test_consolidation_strategies.py` | `VERIFIED` | |
| REQ-032 | Artifact manifests | `08-security/MODEL_PROVENANCE.md` | `security/provenance.py` | `tests/security/test_provenance_registry.py` | `VERIFIED` | |
| REQ-033 | Optional Ed25519 signatures | `08-security/MODEL_PROVENANCE.md` | `security/provenance.py` | `test_manifest_signature_is_optional_and_explicit` | `VERIFIED` | Optional dependency |
| REQ-034 | Model registry approvals/deploy/rollback | `08-security/MODEL_PROVENANCE.md` | `security/model_registry.py` | `tests/security/test_provenance_registry.py` | `VERIFIED` | |
| REQ-035 | Checkpoint path/deserialization safety | `08-security/CHECKPOINT_SECURITY.md` | `security/paths.py` | `tests/security/test_checkpoint_security.py` | `VERIFIED` | |
| REQ-036 | Secret scan + SBOM | `08-security/SECURITY_CONTROLS.md` | `security/scanner.py` | `tests/unit/test_backends_security.py` | `VERIFIED` | |
| REQ-037 | Metrics + Prometheus text | `09-observability/METRICS.md` | `observability/telemetry.py` | `tests/unit/test_observability_dashboard.py` | `VERIFIED` | |
| REQ-038 | Structured logs + redaction | `09-observability/LOGGING.md` | `observability/telemetry.py` | `test_structured_logger_redacts_secrets` | `VERIFIED` | |
| REQ-039 | Tracing + snapshot | `09-observability/TRACING.md` | `observability/telemetry.py`, `snapshot.py` | `test_tracer_records_nested_spans` | `VERIFIED` | |
| REQ-040 | Read-only dashboard + CSP | `02-architecture/ADR/ADR-009.md` | `dashboard/server.py`, `dashboard/static/` | `test_dashboard_serves_ui_api_and_security_headers` | `VERIFIED` | 10 panels |
| REQ-041 | 2-process gloo smoke | `05-runtime/DISTRIBUTED_EXECUTION.md` | `distributed/smoke.py` | `tests/integration/test_distributed_prereqs.py` | `VERIFIED` | 2 local processes |
| REQ-042 | Sharded checkpoint integrity | `05-runtime/DISTRIBUTED_EXECUTION.md` | `distributed/checkpoint_shard.py` | `test_sharded_checkpoint_round_trip_is_exact` | `VERIFIED` | |
| REQ-043 | Expert placement plan | `05-runtime/DISTRIBUTED_EXECUTION.md` | `distributed/expert_placement.py` | `test_placement_plan_balances_and_never_loses_experts` | `VERIFIED` | Planning only |
| REQ-044 | Proposal agents + governance | `06-intelligence/MULTI_AGENT_EVOLUTION.md` | `intelligence/agents.py` | `tests/unit/test_intelligence.py` | `VERIFIED` | Rule-based |
| REQ-045 | Labelled digital twin | `06-intelligence/MULTI_AGENT_EVOLUTION.md` | `intelligence/digital_twin.py` | `test_digital_twin_is_labelled_and_does_not_claim_quality` | `VERIFIED` | Simulated/estimated |
| REQ-046 | Runtime MoE discovery | `02-architecture/COMPONENT_DESIGN.md` | `model_integration/discovery.py` | `tests/unit/test_model_discovery.py` | `VERIFIED` | |
| REQ-047 | Multi-seed protocol | `07-validation/BENCHMARK_PROTOCOL.md` | `benchmarks/protocol.py` | `tests/scientific/test_protocol.py` | `VERIFIED` | 3 seeds, synthetic |
| REQ-048 | Zero-downtime evidence | `05-runtime/ZERO_DOWNTIME_RUNTIME.md` | `experiments/zero_downtime_demo.py` | direct run | `VERIFIED` | Synthetic mock model |
| REQ-049 | Real-model validation | `07-validation/SCIENTIFIC_VALIDATION.md` | `model_integration/loader.py` (structural) | none | `BLOCKED` | No checkpoint |
| REQ-050 | Production/GPU/multi-node validation | `10-roadmap/RELEASE_CRITERIA.md` | partial adapters/planners | GPU tests skipped | `BLOCKED` | No GPU/NCCL/vLLM/human audit |

## 3. Rollup

| Status | Count |
| :--- | ---: |
| `VERIFIED` | 44 |
| `IMPLEMENTED` | 2 |
| `BLOCKED` | 4 |
| `TESTED` | 0 |
| `SPECIFIED` | 0 |
| `NOT_STARTED` | 0 |
| **Total** | **50** |

46 rows have implementation evidence (44 `VERIFIED` + 2 `IMPLEMENTED`); 4 are `BLOCKED` by external resources.

## 4. Notes on Honesty

- `VERIFIED` is scoped: synthetic demos do not validate real model quality.
- REQ-024 and REQ-048 are verified only for mechanics on `MockMoEModel`.
- REQ-027, REQ-028, REQ-049, REQ-050 are blocked, not partially credited.
- REQ-002 lacks a failure-injection test and remains `IMPLEMENTED`.
- REQ-018 has component coverage but no dedicated detector test.
- The matrix does not claim production readiness.

## 5. Verification

```bash
pytest tests/ -q
# 169 passed, 2 skipped
```
