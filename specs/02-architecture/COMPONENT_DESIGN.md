# Component Design — D-MoE 3.0

- **Status:** `IMPLEMENTED` with per-component tests
- **Scope:** Responsibilities, public contracts and failure behavior of each component.
- **Verification:** See each component entry; full suite `pytest tests/ -q`.
- **Limitations:** Contracts are Python-level; there is no RPC/IDL. Some components are not wired into every path.

---

## 1. Configuration — `dynamic_moe_system/config.py`

**Responsibility:** Validate and persist the entire system configuration.

**Public contract:**
- `MoESystemConfig.from_dict(data) -> MoESystemConfig`
- `MoESystemConfig.load_json(path)`, `save_json(path)`
- `migrate_config(data) -> dict`
- `CONFIG_SCHEMA_VERSION = 3`

**Behavior:**
- `extra="forbid"` on every nested model.
- Range checks on numeric fields.
- Cross-field checks: experts per token ≤ experts; `top_k ≤ max_top_k`; memory pressure low < high; distributed world size ≥ 2 when enabled.
- Schema v1 → v2 → v3 migration is explicit and non-destructive.

**Failure:** `ConfigError` with a joined field message; no silent defaults for unknown keys.

**Tests:** `tests/unit/test_config_strict.py`.

---

## 2. Audit Event Bus — `dynamic_moe_system/core/events.py`

**Responsibility:** Append-only audit log with hash chaining.

**Public contract:** `EventBus(path=None)`, `publish(event_type, actor, payload, causation_id)`, `history()`, `verify_chain()`, `subscribe()`.

**Behavior:** Each event contains `event_id`, `timestamp`, `previous_hash`, `event_hash` and optional `causation_id`. Persistence appends one JSON object per line and calls `fsync`.

**Failure:** A corrupt line raises on load; there is no repair path. `verify_chain()` reports index and mismatch type.

**Tests:** No dedicated test. Used by genome, evolution and runtime.

**Limitation:** `verify_chain()` detects modification of in-memory or loaded events but cannot detect truncation of the tail without an external anchor.

---

## 3. Policy Engine — `dynamic_moe_system/core/policies.py`

**Responsibility:** Convert evidence into a promotion decision.

**Public contract:** `PromotionEvidence`, `PromotionPolicy.evaluate()`, `GateResult`, `PolicyDecision`.

**Gate checks:** tests, holdout dataset, quality improvement, loss regression, optional shadow, manifest, optional signature, security findings.

**Failure:** Returns `GateStatus.FAIL` with reasons; does not raise. Human override is possible only when `allow_human_override` and `human_approved` are true, and is recorded in `details.override`.

**Tests:** Exercised by `tests/integration/test_zero_downtime_runtime.py`.

---

## 4. Expert Genome — `dynamic_moe_system/expert_genome/`

| File | Responsibility |
| :--- | :--- |
| `models.py` | Pydantic `ExpertGenome`, `ArtifactReference`, `MutationRecord`, `EvaluationRecord`, `GenomeState`, transition table |
| `artifacts.py` | Safetensors artifact store with SHA-256, byte size and verification |
| `registry.py` | Atomic JSON registry with bounded revisions and rollback |
| `lineage.py` | Parent/child graph with cycle detection |
| `manager.py` | Creation, lifecycle transitions, evaluation/mutation records, promotion gates |

**Key contract:** `ExpertGenomeManager.transition()` refuses `APPROVED`/`ACTIVE` without a passing evaluation and verified artifacts.

**Tests:** `tests/unit/test_expert_genome.py`.

**Limitation:** The manager is not automatically invoked by the trainer; orchestration is explicit.

---

## 5. Evolution — `dynamic_moe_system/evolution/`

| Module | Responsibility | Safety mechanism |
| :--- | :--- | :--- |
| `access.py` | Tensor access per layer/expert | Structural validation |
| `mutate.py` | Scale/noise/sparsify | Relative delta bound + exact snapshot revert |
| `split.py` | Router k-means separation, clone, gain/retention gate | Full model snapshot + rollback |
| `prune.py` | Multi-factor utility, quarantine, archive/restore | Persistent cycles + checkpoint |
| `meta.py` | UCB/epsilon-greedy/greedy strategy selection | Quality-first reward |
| `engine.py` | Orchestrates operations and records rewards | Per-cycle operation cap |

**Tests:** `tests/unit/test_evolution_operations.py`.

**Limitations:**
- Split uses 2-means on router probabilities, not a learned sub-cluster model.
- Utility weights are configurable heuristics, not learned values.
- Prune restore reinserts at a new index; router behavior may differ.

---

## 6. Continual Learning — `dynamic_moe_system/continual_learning/`

| Module | Responsibility |
| :--- | :--- |
| `ewc.py` | Diagonal Fisher, penalty, online merge/decay |
| `replay.py` | Deduplicated, balanced, capacity/byte-bounded buffer |
| `forgetting.py` | Distillation loss, forgetting report |
| `engine.py` | Compose EWC/replay/KD/LwF/projection, task boundary and drift detectors |

**Public contract:** `ContinualLearningEngine.prepare_task`, `augment_experiences`, `auxiliary_loss`, `apply_gradient_projection`, `evaluate_task`, `evaluate_retention`, `forgetting_report`, `state_dict`/`load_state_dict`.

**Tests:** `tests/unit/test_continual_learning.py`, `tests/integration/test_continual_trainer.py`.

**Limitations:** Gradient projection is a diagonal approximation; task-boundary and drift detectors are threshold heuristics; no real task sequence was benchmarked.

---

## 7. Inference Plane — `dynamic_moe_system/runtime/`

| Module | Responsibility |
| :--- | :--- |
| `versions.py` | `ModelVersion`, states, fingerprints |
| `inference.py` | Registry, leases, promotion, rollback, drain, shadow, archive |
| `controller.py` | `ZeroDowntimeController` job lifecycle and promotion workflow |
| `memory.py` | L1/L2/L3 expert memory, eviction, leases |
| `backends.py` | Capability matrix and assertion |
| `vllm_adapter.py` | Optional external engine control plane |

**Tests:** `tests/integration/test_zero_downtime_runtime.py`, `tests/unit/test_memory_manager.py`, `tests/unit/test_backends_security.py`.

**Limitations:** Process-local only; no cross-process lease coordination; no live vLLM engine; no CUDA path executed.

---

## 8. Routing — `dynamic_moe_system/routing/strategies.py`

**Responsibility:** Produce normalized expert selections under multiple policies and monitor health.

**Strategies:** top-k, confidence-aware, load-aware, hierarchical, domain-aware, multi-objective adaptive.

**Safety:** `RoutingHealthMonitor` detects collapse/saturation and provides a fallback route. `RoutingPolicyComparator` evaluates all strategies on the same logits.

**Tests:** `tests/unit/test_routing_strategies.py`.

**Limitation:** Strategies are evaluated on synthetic logits; no production traffic calibration exists.

---

## 9. Consolidation — `dynamic_moe_system/consolidation/strategies.py`

**Responsibility:** Determine functional redundancy and merge safely.

**Mechanisms:** Activation signatures with expert masking, functional behavior masks, functional similarity, Fisher-weighted merge, validation callback and rollback.

**Tests:** `tests/unit/test_consolidation_strategies.py`.

**Limitation:** Fisher weights come from available statistics; merge is an interpolation, not task-vector arithmetic.

---

## 10. Security — `dynamic_moe_system/security/`

| File | Responsibility |
| :--- | :--- |
| `paths.py` | Root confinement, suffix allow-list, safe deserialization, redaction |
| `provenance.py` | Manifests, SHA-256, optional Ed25519 signing/verification |
| `model_registry.py` | Approval, promotion, rollback, deployment history |
| `scanner.py` | Secret pattern scan, dependency inventory, SBOM |

**Tests:** `tests/security/test_checkpoint_security.py`, `tests/security/test_provenance_registry.py`, `tests/unit/test_backends_security.py`.

**Limitation:** `cryptography` is optional; unsigned manifests are integrity-only (`ok=False` by default) and never treated as authentic. The default registry requires a valid signature.

---

## 11. Observability — `dynamic_moe_system/observability/`

- `MetricRegistry`: counters, gauges, histograms; snapshot and Prometheus text.
- `StructuredLogger`: JSON records with redaction.
- `Tracer`: nested spans with attributes and durations.
- `build_system_snapshot`: aggregates sections for dashboard consumption.

**Tests:** `tests/unit/test_observability_dashboard.py`.

**Limitation:** In-memory, lossy on restart, no exporter or retention.

---

## 12. Dashboard — `dynamic_moe_system/dashboard/server.py`

**Responsibility:** Read-only localhost UI and JSON API.

**Endpoints:** `/api/health`, `/api/snapshot`, `/api/prometheus`, static `/index.html`, `/app.js`, `/styles.css`.

**Security:** CSP, `X-Frame-Options: DENY`, `nosniff`, `no-referrer`, `no-store`; POST returns 405; static path traversal blocked.

**Tests:** `tests/unit/test_observability_dashboard.py`.

**Limitation:** No authentication; intended for localhost only. The SPA has 10 panels but no live websocket updates.

---

## 13. Distributed — `dynamic_moe_system/distributed/`

| File | Responsibility | Claim |
| :--- | :--- | :--- |
| `process_group.py` | gloo init/destroy, all-reduce, barrier | Local process group |
| `smoke.py` | 2-process correctness test | Real gloo, 2 local processes |
| `checkpoint_shard.py` | Sharded safetensors + verified reassembly | Exact round-trip |
| `expert_placement.py` | Load-balanced placement plan | `PLANNED_NOT_EXECUTED` |

**Tests:** `tests/integration/test_distributed_prereqs.py`.

**Limitation:** No NCCL, no multi-node, no expert-parallel execution.

---

## 14. Intelligence — `dynamic_moe_system/intelligence/`

- 8 proposal-only agents + governance agent.
- `ProposalStore` is atomic JSON.
- `AutonomousResearchOrchestrator` runs agents, applies governance, persists proposals.
- `DigitalTwin` labels outputs `SIMULATED`/`ESTIMATED`; quality is not estimated.

**Tests:** `tests/unit/test_intelligence.py`.

**Limitation:** Agents use rule-based heuristics, not LLM reasoning. Proposals are never executed automatically.

---

## 15. Model Integration — `dynamic_moe_system/model_integration/`

- `loader.py`: synthetic/real mode, provenance, fingerprint, safe loading.
- `capabilities.py`: declared architecture capabilities with evidence.
- `discovery.py`: runtime introspection of actual MoE structure.

**Tests:** `tests/unit/test_model_loader.py`, `tests/unit/test_model_discovery.py`, `tests/integration/test_adapter_capabilities.py`.

**Limitation:** No real pretrained checkpoint is available; real mode is only tested with a locally constructed checkpoint fixture.

---

## 16. Cross-Component Sequences

### Promotion

```text
Evolution/Controller
  -> PromotionPolicy.evaluate(PromotionEvidence)
  -> GateResult(PASS)
  -> InferencePlane.promote(version, decision)
  -> fingerprint check
  -> active pointer swap
  -> EventBus MODEL_PROMOTED
```

### Failure rollback

```text
Training error / failed gate
  -> InferencePlane keeps active version
  -> candidate state ROLLED_BACK
  -> EventBus MODEL_ROLLED_BACK (only for explicit rollback)
```

## 17. Status Summary

All components above are implemented and have at least one automated test except `EventBus` (implemented, untested), the GPU scheduler (not implemented) and live vLLM execution (blocked).
