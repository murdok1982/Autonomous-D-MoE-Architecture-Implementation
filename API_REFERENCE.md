# API Reference — D-MoE 3.0

This reference lists the stable public interfaces. Internal modules may change. All examples assume `from __future__ import annotations` not required.

## 1. Configuration

### `dynamic_moe_system.config.MoESystemConfig`

| Method | Contract |
| :--- | :--- |
| `from_dict(data)` | Strict validation + migration; raises `ConfigError` |
| `load_json(path)` | Load, migrate, validate |
| `save_json(path)` | Atomic write of the validated model |
| `to_dict()` | JSON-compatible dump |

Nested sections: `model`, `training`, `routing`, `novelty`, `utility`, `teacher`, `buffer`, `telemetry`, `neurogenesis`, `continual`, `lifecycle`, `execution`, `security`, `validation`, `runtime`, `memory`, `genome`, `evolution`, `observability`, `distributed`. `schema_version` is 3.

## 2. Core policies & events

### `core.policies.PromotionEvidence`

Fields include `baseline_quality`, `candidate_quality`, `baseline_loss`, `candidate_loss`, `shadow_samples`, `shadow_agreement`, `validation_dataset_id`, `validation_dataset_holdout`, test flags, security counts, `artifact_manifest_verified`, `signature_verified`, `human_approved`.

### `core.policies.PromotionPolicy.evaluate(evidence) -> GateResult`

Checks configured gates and returns `GateResult(name, status=PASS|FAIL|NOT_EVALUATED, reason, details)`.

### `core.events.EventBus`

`publish(event_type, actor, payload, causation_id) -> Event`, `history(event_type=None, limit=None)`, `verify_chain() -> (bool, errors)`, `subscribe(callback)`. Events are hash-chained and persisted atomically (append + fsync).

## 3. Expert Genome

### `expert_genome.ExpertGenomeManager`

| Method | Contract |
| :--- | :--- |
| `register_creation(adapter, expert_index, domain, parent_ids=None, ...)` | Extract weights → safetensors, hash, create genome |
| `record_evaluation(expert_id, dataset_id, dataset_version, metrics, passed, split="validation")` | Append immutable evaluation |
| `transition(expert_id, state, reason)` | Validated lifecycle transition; APPROVED/ACTIVE require passing eval + verified artifacts |
| `record_mutation(...)`, `record_statistics(...)` | Append evidence |
| `lineage()` | `LineageGraph` |
| `serving_genomes()` | ACTIVE/DEGRADED genomes |
| `to_snapshot()` | Counts, lineage, experts |

### `expert_genome.GenomeRegistry`

`register`, `get`, `list(state=None, domain=None)`, `put`, `transition`, `rollback(expert_id, version=None)`, `revisions`. Atomic JSON persistence.

### `expert_genome.ExpertArtifactStore`

`save_expert(expert_id, adapter, expert_index, metadata)`, `verify(reference)`, `load(reference)`. Safetensors only; SHA-256 over file bytes.

## 4. Evolution

### `evolution.ExpertMutator.mutate(expert_id, expert_idx, kind, strength, fraction, seed)`

Kinds: `scale`, `noise`, `dropout_sparsify`. Returns `MutationResult`; aborts and restores if relative delta exceeds `max_relative_delta`. `revert(mutation_id, expert_idx)` restores exact bytes.

### `evolution.ExpertSplitter.split(source_index, domain, probe_loader, evaluate, ...)`

Collects router activations, runs 2-means, requires separation and routed samples, clones source, optional `train_candidate(new_index)`, evaluates gain/retention. Rejected splits roll back structurally.

### `evolution.ExpertPruner.decide(evidence) -> PruneDecision`

Actions: `keep`, `quarantine`, `prune`. Persistent quarantine cycles. `prune(expert_id, index, decision)` archives then removes; `restore(archived_expert_id, domain)` appends a new expert with archived weights.

### `evolution.MetaLearner`

`select(available=None, seed=None)`, `record(strategy, reward, metadata)`, `best()`, `snapshot()`. Selectors: `ucb`, `epsilon_greedy`, `greedy`.

## 5. Continual learning

### `continual_learning.ContinualLearningEngine`

| Method | Contract |
| :--- | :--- |
| `prepare_task(samples=None, fisher_batches=None)` / `register_task(...)` | Anchor + optional Fisher |
| `augment_experiences(new_samples, seed=None)` | Add replay rows |
| `snapshot_teacher()` / `clear_teacher()` | Frozen pre-update copy for LwF/KD |
| `auxiliary_loss(student_logits, labels, teacher_logits)` | EWC + distillation/LwF term |
| `apply_gradient_projection()` | Diagonal importance attenuation |
| `update_online_after_training(fisher_loader)` | Compute + merge Fisher |
| `evaluate_task(loader)`, `evaluate_retention(task_loaders)`, `forgetting_report()` | Measured loss metrics |
| `state_dict()` / `load_state_dict(payload)` | Persistence |

## 6. Runtime

### `runtime.InferencePlane`

| Method | Contract |
| :--- | :--- |
| `register_candidate(model, metadata=None)` | Add candidate version |
| `acquire(version_id=None) -> lease` | Lease increments refcount; use as context manager |
| `execute(operation, version_id=None)` | Run under lease |
| `promote(version_id, decision=None, force=False, reason="")` | Atomic swap; rejects non-PASS policy or changed fingerprint |
| `rollback(reason="")` | Restore previous active |
| `shadow(candidate_id, operation, agreement=None)` | Compare candidate vs active without swapping |
| `drain(timeout=None)` | Wait until non-active leases release |
| `refresh_fingerprint(version_id)` | Recompute candidate fingerprint after isolated training |
| `verify_active_integrity()` | Exact fingerprint check |
| `stats()` | Versions, promotions, rollbacks, shadow comparisons |

### `runtime.ZeroDowntimeController`

`create_candidate`, `train_candidate(train_fn, metadata)`, `wait`, `status`, `shadow`, `evaluate_and_promote(evidence, force=False)`, `rollback`.

### `runtime.ExpertMemoryManager`

`register(expert_id, payload, pinned=False)`, `acquire`, `release`, `evict`, `prefetch`, `metrics`, `pressure`, `entry`, `list_entries`. Raises `MemoryPressureError`, `EvictionError`.

### `runtime` backend helpers

`describe_backend(name)`, `detect_backend()`, `assert_operation_supported(backend, operation)`, `probe_vllm()`, `VLLMControlPlane`.

## 7. Routing

`build_strategy(name, config)`, `RoutingDecision`, `RoutingHealthMonitor`, `RoutingPolicyComparator`, `ExpertRuntimeStats`. Strategies: `top_k`, `hierarchical`, `load_aware`, `confidence_aware`, `domain_aware`, `adaptive`.

## 8. Consolidation

`FunctionalConsolidation.consolidate(layer_idx, idx_a, idx_b, evaluator, probe_loader, strategy="functional"|"activation"|"fisher", ...)`, plus `activation_signature`, `functional_behavior`, `functional_similarity`, `fisher_weighted_merge`.

## 9. Security

### `security.provenance`

`build_manifest(root, files, model_id, ...)`, `write_manifest`, `load_manifest`, `verify_manifest(root, public_key_b64=None) -> VerificationResult`, `generate_keypair`, `sign_manifest`, `verify_signature`.

### `security.ModelRegistry`

`ModelRegistry(path, require_signature=True, allow_unsigned=False)` or `ModelRegistry.from_security_config(path, config)`.
`register`, `get`, `list`, `record_evaluation`, `approve`, `promote`, `rollback`, `archive`, `active`.
Approval requires manifest integrity + tests + clean security counts + signature policy; promotion re-verifies the artifact. `rollback()` restores the recorded previous version and refuses rejected/quarantined targets. Unsigned artifacts are integrity-only unless `allow_unsigned=True` is explicitly configured.

### `security.scanner`

`scan_secrets(root)`, `dependency_inventory()`, `generate_sbom(path)`, `file_sha256(path)`.

## 10. Observability & dashboard

`MetricRegistry.inc/set/observe/snapshot/prometheus_text`, `StructuredLogger`, `Tracer.span`, `build_system_snapshot(...)`, `DashboardServer(snapshot_provider, host, port).start()/stop()`, `serve_snapshot_file(path, ...)`.

Dashboard endpoints:

| Method | Path | Response |
| :--- | :--- | :--- |
| GET | `/` | static SPA |
| GET | `/api/snapshot` | JSON snapshot |
| GET | `/api/health` | JSON health |
| GET | `/api/prometheus` | Prometheus text (if provider) |
| POST | any | 405 read-only |

## 11. Distributed

`init_process_group`, `destroy_process_group`, `all_reduce_sum`, `barrier`, `save_sharded`, `load_sharded`, `list_shards`, `ExpertPlacementPlanner.plan(expert_loads, pinned=None)`. Scope: gloo smoke + shards + planning only.

## 12. Intelligence

`AutonomousResearchOrchestrator.run(context)`, `.report(context)`; `Proposal`, `ProposalStatus`, `GovernanceAgent.validate`; `DecisionEngine.decide(proposals)` / `DecisionRecord`; `DigitalTwin.estimate_step(operations)`, `.simulate_failure(scenario)`, `.replay(operations)`; `TwinTopology`, `TwinExpert`.

## 13. Benchmarks

`ProtocolSpec`, `MultiSeedProtocol(spec, registry).run(variant_fn, command, dataset_hashes)`, `reproducibility_manifest(...)`, `write_benchmark_report(run, path)`, `ExperimentRegistry`, `ExperimentRecord`.

## 14. Errors

| Exception | Raised by |
| :--- | :--- |
| `ConfigError` | config load/validation/migration |
| `PromotionRejected` | runtime promotion policy/fingerprint |
| `VersionNotFound` | unknown version id |
| `InferencePlaneError` | no active model / unserviceable version |
| `GenomeTransitionError` | illegal lifecycle or missing evidence |
| `MutationError` | unknown mutation / unknown revert id |
| `MemoryPressureError` / `EvictionError` | memory manager |
| `ManifestError` | missing optional crypto dependency |
| `RegistryError` | model registry approval/promotion |
| `ShardError` | checkpoint shard corruption/missing manifest |
| `VLLMUnavailable` | vLLM not installed / no engine |
| `ProtocolError` | unmeasured metrics or invalid protocol run |
