# Acceptance Criteria — D-MoE 3.0

- **Status:** `ACTIVE`
- **Scope:** Executable acceptance criteria. An `AC` is met only when its verification command passes in this workspace.
- **Implementation:** Mapped per criterion.
- **Verification:** Commands listed below; full suite is `pytest tests/ -q`.
- **Limitations:** Criteria that require real checkpoints, CUDA, vLLM or multi-node are explicitly not met.

---

## 1. Rules

1. An `AC-XX` is `[x]` only with a passing automated test or a recorded measured run.
2. Synthetic evidence satisfies only criteria explicitly scoped to synthetic mechanics.
3. A skipped test does not satisfy an acceptance criterion.
4. Criteria may be `BLOCKED`; they may not be silently removed.
5. No acceptance criterion may cite a number not present in a result artifact.

## 2. Control Plane

- [x] **AC-01 — Strict config rejects unknown keys.**
  - Given a config with an unknown field, when loaded, then `ConfigError` is raised.
  - Test: `tests/unit/test_config_strict.py::test_unknown_keys_are_rejected_not_silently_dropped`

- [x] **AC-02 — Config ranges and cross-field rules.**
  - Given invalid ranges or `top_k > max_top_k`, when validated, then an error is raised.
  - Test: `tests/unit/test_config_strict.py::test_ranges_and_cross_field_validation`

- [x] **AC-03 — Legacy migration is explicit.**
  - Given a v1 document, when migrated, then schema v3 is produced without mutating the input.
  - Test: `tests/unit/test_config_strict.py::test_legacy_v1_migration_is_explicit_and_reproducible`

- [ ] **AC-04 — Audit chain verifies.**
  - Given published events, when `verify_chain()` runs, then it returns `(True, [])`.
  - Implementation exists (`core/events.py`); **no dedicated test**. Status: `IMPLEMENTED`, not accepted.

- [x] **AC-05 — Promotion policy blocks failing evidence.**
  - Given missing holdout/manifest/tests or security findings, when evaluated, then the gate fails.
  - Test: `tests/integration/test_zero_downtime_runtime.py::test_policy_rejects_candidate_and_keeps_active`

## 3. Expert Genome and Evolution

- [x] **AC-06 — Artifact hash verification.**
  - Given a saved expert artifact, when verified, then SHA-256 matches; tampering fails.
  - Test: `tests/unit/test_expert_genome.py::test_genome_artifact_is_hashed_and_verified`

- [x] **AC-07 — Promotion requires evaluation.**
  - Given no passing evaluation, when transitioning to `APPROVED`, then `GenomeTransitionError` is raised.
  - Test: `test_promotion_requires_passing_evaluation`

- [x] **AC-08 — Registry revision rollback.**
  - Given multiple revisions, when rolling back, then the selected prior version is restored.
  - Test: `test_registry_persists_revisions_and_rollback`

- [x] **AC-09 — Lineage rejects pathological graphs.**
  - Given unknown parent or cycle, when building lineage, then an error is raised.
  - Test: `test_lineage_detects_unknown_parents_and_cycles`

- [x] **AC-10 — Mutation is bounded and reversible.**
  - Given a mutation above the relative limit, when applied, then it is rejected; a valid mutation reverts exactly.
  - Tests: `test_mutation_is_bounded_and_exactly_reversible`, `test_mutation_above_limit_rolls_back`

- [x] **AC-11 — Split requires evidence and rolls back.**
  - Given insufficient separation or gain, when split runs, then it is rejected and topology is restored.
  - Test: `test_split_rejects_without_evidence_and_accepts_forced_candidate`

- [x] **AC-12 — Pruning requires quarantine and is restorable.**
  - Given utility below threshold for fewer than N cycles, when deciding, then no prune occurs; after N cycles, prune archives and restore works.
  - Test: `test_prune_requires_quarantine_and_is_restorable`

- [x] **AC-13 — Meta-learner explores then exploits.**
  - Given rewards, when selecting, then the best strategy is selected after exploration.
  - Test: `test_meta_learner_explores_then_exploits`

- [x] **AC-14 — Quality is never traded for throughput.**
  - Given throughput gain and quality loss, when rewarded, then the reward is penalized.
  - Test: `test_evolution_reward_never_trades_quality_for_throughput`

## 4. Continual Learning

- [x] **AC-15 — EWC penalty exact and non-negative.**
  - Test: `tests/unit/test_continual_learning.py::test_ewc_penalty_is_exact_and_non_negative`

- [x] **AC-16 — Replay deduplicated, balanced and bounded.**
  - Test: `test_replay_is_deduplicated_balanced_and_bounded`

- [x] **AC-17 — Forgetting deterministic.**
  - Test: `test_forgetting_metrics_are_deterministic`

- [x] **AC-18 — Distillation loss properties.**
  - Test: `test_distillation_loss_properties`

- [x] **AC-19 — Engine composes components.**
  - Test: `test_engine_combines_components`

- [x] **AC-20 — Trainer uses explicit holdout.**
  - Given a holdout dataset, when training, then status is `VERIFIED_HOLDOUT`.
  - Test: `tests/integration/test_continual_trainer.py::test_training_uses_explicit_holdout_and_reports_verified`

- [x] **AC-21 — Strict mode blocks without holdout.**
  - Test: `test_strict_mode_blocks_without_holdout`

- [x] **AC-22 — Train/validation leakage is blocked.**
  - Test: `test_train_validation_leakage_is_blocked`

- [x] **AC-23 — Missing holdout is unverified, not reused.**
  - Test: `test_no_holdout_is_marked_unverified_not_reused`

## 5. Inference Plane

- [x] **AC-24 — Inference continues while candidate trains.**
  - Given an active model and a training candidate, when requests run, then active fingerprint is unchanged and requests succeed.
  - Test: `tests/integration/test_zero_downtime_runtime.py::test_inference_continues_while_candidate_trains_and_old_lease_drains`

- [x] **AC-25 — Rejected promotion keeps active version.**
  - Test: `test_policy_rejects_candidate_and_keeps_active`

- [x] **AC-26 — In-place candidate mutation detected.**
  - Test: `test_in_place_mutation_of_candidate_is_detected`

- [x] **AC-27 — Shadow never changes active.**
  - Test: `test_shadow_comparison_never_changes_active`

- [x] **AC-28 — L3 memory round-trip exact.**
  - Test: `tests/unit/test_memory_manager.py::test_l3_persistence_round_trip_exact`

- [x] **AC-29 — Leased expert is never evicted.**
  - Test: `test_leased_expert_is_never_evicted`

- [x] **AC-30 — L1 pressure demotes to L2 before disk.**
  - Test: `test_l1_pressure_demotes_to_l2_before_disk`

- [x] **AC-31 — Oversized expert rejected under pressure.**
  - Test: `test_memory_pressure_rejects_oversized_expert`

- [x] **AC-32 — Backend capabilities explicit and conservative.**
  - Test: `tests/unit/test_backends_security.py::test_backend_capabilities_are_explicit_and_conservative`

- [x] **AC-33 — vLLM never faked.**
  - Test: `test_vllm_adapter_never_fakes_an_engine`

- [x] **AC-34 — Zero-downtime demo evidence.**
  - Given the demo runs, then over 100 requests are served, active fingerprint unchanged, promotion PASS, rollback OK.
  - Run: `python -m experiments.zero_downtime_demo`
  - Status: `SYNTHETICALLY_VALIDATED`

## 6. Routing and Consolidation

- [x] **AC-35 — All routing strategies valid.**
  - Test: `tests/unit/test_routing_strategies.py::test_all_strategies_produce_valid_normalised_routes`

- [x] **AC-36 — Load-aware penalizes saturation.**
  - Test: `test_load_aware_penalises_saturated_expert`

- [x] **AC-37 — Multi-objective excludes unavailable expert.**
  - Test: `test_multiobjective_excludes_unavailable_expert`

- [x] **AC-38 — Health monitor detects collapse and falls back.**
  - Test: `test_health_monitor_detects_collapse_and_fallback`

- [x] **AC-39 — Comparator records every strategy.**
  - Test: `test_policy_comparator_records_each_strategy`

- [x] **AC-40 — Functional signatures measured.**
  - Test: `tests/unit/test_consolidation_strategies.py::test_activation_and_behavior_signatures_are_measured`

- [x] **AC-41 — Dissimilar experts not consolidated.**
  - Test: `test_functional_consolidation_rejects_dissimilar_experts_without_mutation`

- [x] **AC-42 — Fisher merge validates and rolls back.**
  - Test: `test_fisher_merge_with_validation_and_rollback`

## 7. Security

- [x] **AC-43 — Manifest detects tampering.**
  - Test: `tests/security/test_provenance_registry.py::test_manifest_detects_tampering`

- [x] **AC-44 — Signature optional and explicit.**
  - Test: `test_manifest_signature_is_optional_and_explicit`

- [x] **AC-45 — Registry requires manifest and tests.**
  - Test: `test_registry_requires_manifest_and_tests_before_promotion`

- [x] **AC-46 — Registry rejects security findings.**
  - Test: `test_registry_rejects_approval_with_security_findings`

- [x] **AC-47 — Path traversal and unsafe suffixes rejected.**
  - Tests: `tests/security/test_checkpoint_security.py::test_path_traversal_is_rejected`, `test_disallowed_suffix_is_rejected`

- [x] **AC-48 — Arbitrary pickle rejected.**
  - Test: `test_safe_torch_load_rejects_arbitrary_pickles`

- [x] **AC-49 — Secret redaction.**
  - Test: `test_secret_redaction`

- [x] **AC-50 — Secret scan and SBOM.**
  - Test: `tests/unit/test_backends_security.py::test_secret_scanner_and_sbom`

## 8. Observability

- [x] **AC-51 — Prometheus metrics and percentiles.**
  - Test: `tests/unit/test_observability_dashboard.py::test_metrics_registry_prometheus_and_percentiles`

- [x] **AC-52 — Logger redacts secrets.**
  - Test: `test_structured_logger_redacts_secrets`

- [x] **AC-53 — Nested spans.**
  - Test: `test_tracer_records_nested_spans`

- [x] **AC-54 — Snapshot sections.**
  - Test: `test_snapshot_contains_required_sections`

- [x] **AC-55 — Dashboard serves UI/API with security headers.**
  - Test: `test_dashboard_serves_ui_api_and_security_headers`

## 9. Distributed and Intelligence

- [x] **AC-56 — Sharded checkpoint exact round-trip.**
  - Test: `tests/integration/test_distributed_prereqs.py::test_sharded_checkpoint_round_trip_is_exact`

- [x] **AC-57 — Shard corruption detected.**
  - Test: `test_shard_corruption_is_detected`

- [x] **AC-58 — Placement plan balances and preserves experts.**
  - Test: `test_placement_plan_balances_and_never_loses_experts`

- [x] **AC-59 — Real 2-process gloo smoke.**
  - Test: `test_gloo_two_process_smoke_is_real`
  - Measured: value 3.0, expected 3.0, ok true

- [x] **AC-60 — Agents produce governed proposals only.**
  - Test: `tests/unit/test_intelligence.py::test_agents_produce_governed_experiments_only`

- [x] **AC-61 — Governance rejects forbidden actions.**
  - Test: `test_governance_rejects_forbidden_actions`

- [x] **AC-62 — Digital twin labelled and does not claim quality.**
  - Test: `test_digital_twin_is_labelled_and_does_not_claim_quality`

- [x] **AC-63 — Model discovery truthful.**
  - Test: `tests/unit/test_model_discovery.py::test_discovery_reports_real_structure_and_limits`

## 10. Scientific Protocol

- [x] **AC-64 — Multi-seed records and intervals.**
  - Test: `tests/scientific/test_protocol.py::test_protocol_records_seeds_and_reports_confidence_intervals`

- [x] **AC-65 — Real-model protocol requires checkpoint.**
  - Test: `test_real_model_protocol_requires_checkpoint`
  - This verifies the guard, not real-model execution.

- [x] **AC-66 — Unmeasured metrics rejected.**
  - Test: `test_protocol_rejects_unmeasured_metrics`

- [x] **AC-67 — Insufficient seeds rejected.**
  - Test: `test_insufficient_seeds_are_rejected`

- [x] **AC-68 — Synthetic multi-seed report produced.**
  - Run: `python -m experiments.protocol_demo`
  - Report: `results/BENCHMARK_REPORT.md`
  - Status: `SYNTHETICALLY_VALIDATED`; no gain claimed.

## 11. Validation Status Gates

- [x] **AC-69 — Synthetic cannot be marked real/benchmark.**
  - Test: `tests/unit/test_validation_status.py::test_synthetic_cannot_be_marked_real_or_benchmark`

- [x] **AC-70 — Real checkpoint without multi-seed is real-model only.**
  - Test: `test_real_checkpoint_but_no_multi_seed_is_real_model_only`

- [x] **AC-71 — Benchmark/production require full evidence.**
  - Test: `test_benchmark_and_production_require_full_evidence`

## 12. Blocked Acceptance Criteria

These are **not met** and must not be marked `[x]`:

- [ ] **AC-B01 — Real pre-trained MoE checkpoint loaded and evaluated.** Reason: no checkpoint available.
- [ ] **AC-B02 — GPU inference and VRAM planning measured.** Reason: no CUDA device; 2 GPU tests skipped.
- [ ] **AC-B03 — Live vLLM engine promoted and queried.** Reason: vLLM not installed; adapter is control-plane only.
- [ ] **AC-B04 — Multi-node / NCCL execution.** Reason: only 2-process local gloo smoke.
- [ ] **AC-B05 — Human/linguistic evaluation.** Reason: out of scope; no reviewers.
- [ ] **AC-B06 — Production release sign-off.** Reason: research platform; no human audit.

## 13. Verification

```bash
pytest tests/ -q
# Expected: 169 passed, 2 skipped
```

## 14. Limitations

- Criteria cover mechanics, not general model quality.
- Some criteria rely on unit tests of components rather than full-system execution.
- AC-04 (event chain) has no dedicated regression test.
- Blocked criteria remain blocked until external resources are available.
