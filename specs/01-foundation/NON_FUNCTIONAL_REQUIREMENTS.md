# Non-Functional Requirements — D-MoE 3.0

- **Status:** `SPECIFIED`; measured values are limited to the CPU reference environment.
- **Scope:** Performance, reliability, security, maintainability, observability and portability.
- **Implementation:** Cross-cutting; see per-requirement paths.
- **Verification:** `pytest tests/ -q`, `ruff`, `mypy` on the typed core, demo commands.
- **Limitations:** No GPU, real checkpoint, vLLM, multi-node or load-test evidence exists.

---

## 1. Performance

| ID | Requirement | Target | Measured | Status |
| :--- | :--- | :--- | :--- | :--- |
| NFR-P-01 | Version switch must not block inference | No failed in-flight request | over 100 requests served during training | `SYNTHETICALLY_VALIDATED` |
| NFR-P-02 | Test suite runtime | < 60 s on CPU | 15.11 s | `VERIFIED` |
| NFR-P-03 | Memory tier budgets enforced | No eviction of leased/pinned entries | Tested | `VERIFIED` |
| NFR-P-04 | GPU throughput / VRAM efficiency | Measurable improvement | not measured | `BLOCKED` |
| NFR-P-05 | Real-model inference latency | p50/p95 recorded | not measured | `BLOCKED` |
| NFR-P-06 | Distributed scaling efficiency | World size ≥ 2 with measured scaling | gloo 2-process correctness only | `BLOCKED` |

Performance target language is descriptive, not an SLA. The zero-downtime demo uses a tiny mock model; its request count is a correctness signal, not a throughput benchmark.

## 2. Reliability and Recoverability

| ID | Requirement | Implementation | Verification |
| :--- | :--- | :--- | :--- |
| NFR-R-01 | Promotion is all-or-nothing | `InferencePlane.promote`, fingerprint check | `test_zero_downtime_runtime.py` |
| NFR-R-02 | Mutation failure restores exact tensors | `ExpertMutator.revert` | `test_evolution_operations.py` |
| NFR-R-03 | Split rejection rolls back structure | `ExpertSplitter.split` | `test_evolution_operations.py` |
| NFR-R-04 | Pruned expert can be restored | `ExpertPruner.restore` | `test_prune_requires_quarantine_and_is_restorable` |
| NFR-R-05 | Genome registry writes atomically | temp file + `os.replace` | `test_registry_persists_revisions_and_rollback` |
| NFR-R-06 | Training failure rolls back surgery | `AutonomousTrainer._execute_rollback` | `test_trainer_rollback.py` |
| NFR-R-07 | Corrupt shard detected | SHA-256 manifest per shard | `test_shard_corruption_is_detected` |
| NFR-R-08 | Crash-safe event log | append + `fsync` | Implemented; no fault-injection test |

Reliability claims are limited to in-process failures and simulated conditions. No chaos testing, power-loss testing or multi-node failover exists.

## 3. Security

| ID | Requirement | Control |
| :--- | :--- | :--- |
| NFR-S-01 | No arbitrary code from checkpoints | safetensors first; `weights_only=True`; `trust_remote_code=False` |
| NFR-S-02 | Path traversal blocked | `resolve_under_root`, suffix allow-list |
| NFR-S-03 | Secrets not logged | `redact_secrets`, `redact_mapping` |
| NFR-S-04 | Artifact tampering detectable | SHA-256 manifest |
| NFR-S-05 | Signatures explicit | Ed25519 optional; status is `unsigned`/`valid`/`invalid` |
| NFR-S-06 | Promotion requires clean security evidence | `ModelRegistry.approve`, `PromotionPolicy` |
| NFR-S-07 | Dashboard cannot mutate | POST returns 405; CSP `default-src 'self'` |
| NFR-S-08 | Dependency risk visible | `generate_sbom`, `dependency_inventory` |
| NFR-S-09 | Multi-tenant auth | not implemented (out of scope, local trust boundary) |

## 4. Maintainability

| ID | Requirement | Status |
| :--- | :--- | :--- |
| NFR-M-01 | New core uses type hints | Partial: legacy modules use broad dicts |
| NFR-M-02 | Lint passes | `ruff check dynamic_moe_system benchmarks experiments tests` configured |
| NFR-M-03 | Typed core passes mypy | Scoped modules; not the whole repository |
| NFR-M-04 | No placeholder code in production paths | Enforced by review; not machine-checked |
| NFR-M-05 | Public contracts versioned | Config schema v3; manifest schema v1; registry schema v1 |
| NFR-M-06 | Decisions recorded as ADR | `specs/02-architecture/ADR/` |

## 5. Observability

| ID | Requirement | Implementation |
| :--- | :--- | :--- |
| NFR-O-01 | Metrics expose counters/gauges/histograms | `MetricRegistry` |
| NFR-O-02 | Prometheus text format | `prometheus_text()` |
| NFR-O-03 | Structured logs with redaction | `StructuredLogger` |
| NFR-O-04 | Nested spans | `Tracer` |
| NFR-O-05 | Snapshot for external readers | `build_system_snapshot` |
| NFR-O-06 | Read-only dashboard | `DashboardServer` |

Metrics are in-process and non-durable. There is no Prometheus server, scrape configuration, retention or alerting.

## 6. Portability and Environment

| ID | Requirement | Status |
| :--- | :--- | :--- |
| NFR-E-01 | CPU-only operation | `VERIFIED` |
| NFR-E-02 | Python 3.10–3.12 | Declared in `pyproject.toml`; tested on 3.12.16 |
| NFR-E-03 | PyTorch 2.2+ | Tested with 2.15.0+cpu |
| NFR-E-04 | No unconditional CUDA calls | Enforced by tests/planner |
| NFR-E-05 | Optional dependencies isolated | `teacher`, `experiments`, `gpu`, `security` extras |
| NFR-E-06 | Windows/macOS validation | not measured |

## 7. Reproducibility

| ID | Requirement | Status |
| :--- | :--- | :--- |
| NFR-RP-01 | Experiments record seed, hardware, datasets, code version | `benchmarks/protocol.py` |
| NFR-RP-02 | Metrics marked `measured` only | Protocol rejects unmeasured |
| NFR-RP-03 | Intervals reported | Normal approximation, 3 seeds |
| NFR-RP-04 | Real-model reproducibility | `BLOCKED` (no checkpoint) |
| NFR-RP-05 | Bit-exact GPU reproducibility | `BLOCKED` |

## 8. Compliance and Ethics

- No human-subject data is processed.
- No licence-prohibited model or dataset is bundled.
- Synthetic data is labelled and must not be presented as real.
- High-risk proposals require human authorization.
- The project does not claim safety certification or regulatory compliance.

## 9. NFR Verification Plan

```bash
pytest tests/ -q
ruff check dynamic_moe_system benchmarks experiments tests
mypy dynamic_moe_system/model_integration dynamic_moe_system/security \
     dynamic_moe_system/persistence dynamic_moe_system/teachers \
     dynamic_moe_system/continual_learning dynamic_moe_system/validation.py \
     dynamic_moe_system/tokenization.py benchmarks --ignore-missing-imports
python -m experiments.zero_downtime_demo
```

## 10. Limitations

- No load, soak, fuzz or penetration test was executed beyond the unit/security tests.
- No production telemetry backend, alerting or SLO monitoring exists.
- GPU, vLLM, multi-node and real-model NFRs are explicitly unmeasured.
