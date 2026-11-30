# SYSTEM ARCHITECTURE & DESIGN SYSTEM BLUEPRINT

- **Project Name:** D-MoE 3.0 — Autonomous Dynamic Mixture of Experts
- **Architecture Status:** `LOCKED` for the 3.0 reference implementation
- **Primary Runtime & Stack:** Python 3.10–3.12 + PyTorch 2.x (CPU/CUDA) + Hugging Face Transformers 4.44–5.x + Pydantic v2 + Pytest + Ruff + Mypy
- **Last Updated By:** `@architect`

---

## 1. TECH STACK & PINNED DEPENDENCIES

| Layer | Technology / Package | Version | Purpose & Architectural Justification |
| :--- | :--- | :--- | :--- |
| **Core DL** | PyTorch | `>=2.2` | Tensor surgery, autograd isolation, CPU/CUDA execution. |
| **Model integration** | Hugging Face Transformers | `>=4.44,<6` | Real MoE adapters (Qwen2-MoE, Mixtral) and checkpoint I/O. |
| **Validation** | Pydantic | `>=2.6,<3` | Strict schemas for records, experiments, teacher responses. |
| **Persistence** | Safetensors | `>=0.4` | Code-free weight serialization. |
| **Hardware** | psutil | `>=5.9` | RAM/VRAM-aware execution planning. |
| **Testing & QA** | Pytest + pytest-cov | `>=8.0` / `>=5.0` | Unit, integration, scientific and security suites. |
| **Linting / Typing** | Ruff + Mypy | `>=0.5` / `>=1.10` | Progressive static typing and style gates. |
| **Optional teacher** | OpenAI SDK | `>=1.30` | `ProductionTeacher` only; mock never requires network. |
| **Optional experiments** | PyArrow | `>=15` | Parquet export capability; JSONL is the default. |

---

## 2. DIRECTORY & MODULE TOPOLOGY

> **Regla para `@builder`:** Prohibido crear archivos fuera de esta estructura sin actualizar primero este árbol.

```text
dynamic_moe_system/
├── adapters.py                  # Modular/fused adapters, atomic surgery, DynamicRouterGate
├── autonomous_trainer.py        # Transactional training, weighted loss, integrity gate
├── orchestrator.py              # Closed-loop orchestration + neurogenesis/routing APIs
├── config.py                    # Typed configuration for every subsystem
├── validation.py                # Validation states and claim gating
├── tokenization.py              # Single-pass prompt/target masking
├── hooks.py                     # Context-managed forward hooks
├── model_integration/
│   ├── loader.py                # synthetic_mode / real_model_mode + provenance
│   └── capabilities.py          # Test-backed architecture capability registry
├── teachers/
│   ├── base.py                  # TeacherInterface + explicit errors
│   ├── mock.py                  # MockTeacher (synthetic only)
│   ├── production.py            # ProductionTeacher (timeout/retry/rate limit)
│   └── schemas.py               # Structured pairs + quality filter
├── neurogenesis/                # Specialization analyzer, factory, registry, initializer
├── routing/                     # Adaptive router, dynamic top-k, evaluator
├── continual_learning/          # EWC, replay, distillation, forgetting metrics
├── lifecycle/                   # Expert state machine + reversible checkpoints
├── consolidation/               # Redundancy detection + validated merge rollback
├── execution/                   # Hardware-aware execution planner (CPU path)
├── security/                    # Path validation, safe loaders, secret redaction
├── persistence/                 # Exact parameter fingerprints
├── telemetry_and_buffer.py      # ExperienceRecord v3, atomic buffer, dataset
├── moe_consolidator.py          # Utility-aware pruning + cosine merge
├── router_calibrator.py         # Confidence gate + routing metrics
├── tensor_surgeon.py            # Compatibility facade over adapters
├── hardware.py                  # Hardware profile detection
└── telemetry.py                 # Structured JSONL telemetry

benchmarks/
├── datasets.py                  # Versioned synthetic datasets + curated benchmarks
├── dataset_registry.py          # Splits, dedup, contamination checks
├── evaluator.py                 # Token-weighted loss/PPL, hook-safe metrics
├── metrics.py                   # Statistical summaries and metric groups
├── experiment_registry.py       # Immutable ExperimentRecord registry
└── run.py                       # CLI benchmark runner

experiments/
├── experiment_real_moe.py       # Qwen2-MoE synthetic/real modes
└── ablation_study.py            # Measured 6-way ablation

configs/                         # Example configuration files
specs/                           # Audit, constitution, feature specs, security
tests/unit|integration|scientific|security
results/                         # Measured JSON outputs + experiment registry
```

---

### 2.1 D-MoE 3.0 module additions

```text
dynamic_moe_system/
├── config.py                    # Pydantic v2 strict, versioned, migrations
├── core/
│   ├── events.py                # hash-chained audit EventBus
│   └── policies.py              # PromotionPolicy / GateResult / PromotionEvidence
├── expert_genome/
│   ├── models.py                # ExpertGenome + lifecycle states
│   ├── artifacts.py             # safetensors + SHA-256 artifacts
│   ├── registry.py              # atomic JSON registry + revisions/rollback
│   ├── lineage.py               # DAG with cycle detection
│   └── manager.py               # creation, evaluation, transitions, stats
├── evolution/
│   ├── access.py                # tensor views / snapshot / copy
│   ├── mutate.py                # bounded reversible mutations
│   ├── split.py                 # activation clustering + gain/retention gate
│   ├── prune.py                 # utility scoring + quarantine + restore
│   ├── meta.py                  # UCB / epsilon-greedy strategy bandit
│   └── engine.py                # quality-first orchestration
├── continual_learning/
│   └── engine.py                # online EWC, replay, KD/LwF, projection, drift
├── runtime/
│   ├── versions.py              # immutable version + exact fingerprint
│   ├── inference.py             # InferencePlane, leases, shadow, rollback
│   ├── controller.py            # ZeroDowntimeController (train/promote)
│   ├── memory.py                # L1/L2/L3, LRU/LFU/hybrid, safe eviction
│   ├── backends.py              # truthful capability matrix
│   └── vllm_adapter.py          # optional control-plane adapter
├── routing/strategies.py        # top-k/hierarchical/load/confidence/domain/adaptive
├── consolidation/strategies.py  # activation/functional/Fisher consolidation
├── security/
│   ├── provenance.py            # manifests + optional Ed25519
│   ├── model_registry.py        # approvals, deployment, rollback
│   └── scanner.py               # secret scan + SBOM
├── observability/               # metrics, logs, traces, snapshot
├── dashboard/                   # stdlib read-only API + static SPA
├── distributed/                 # gloo smoke, shards, placement planner
├── intelligence/                # proposal-only agents, governance, digital twin
└── model_integration/discovery.py
```

**Plane separation:** Inference Plane = `runtime.inference`; Evolution Plane =
`evolution` + `autonomous_trainer`; Control Plane = `runtime.controller` +
`core.policies` + `security.model_registry`; Observability Plane =
`observability` + `dashboard` + `core.events`.

**Concurrency contract:** active model objects are never mutated in place by the
runtime; promotion swaps a reference under a lock; requests hold leases; retired
versions are archived only after lease release. This is process-local and not
claimed for CUDA graphs or vLLM.

---

## 3. DATA LAYER & SCHEMA CONTRACTS

### Entity: ExperienceRecord (v3)

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `id` | UUID | generated | Stable record identifier. |
| `prompt` / `answer` | str | min length 5 | No record without content. |
| `quality_score` | float? | 0..1 or `None` | Unknown is represented as `None`, never 0.90 by default. |
| `validated` | bool | default `False` | `True` requires method + provenance. |
| `validation_method` | str? | required when validated | e.g. `caller_asserted`, `schema_and_quality_validated`. |
| `teacher` / `teacher_type` | str? | explicit | `mock` / `production` / `human` / `unknown`. |
| `provenance` | str | explicit | `mock`, `production`, `local_caller`, etc. |
| `dataset_id` / `run_id` / `split` | str? | optional | Traceability to dataset and run. |
| `content_hash` | derived | SHA-256 | Prompt + answer + domain + provenance. |

### Entity: ExperimentRecord

| Column | Type | Constraints | Security / Notes |
| :--- | :--- | :--- | :--- |
| `experiment_id` | UUID | immutable | Duplicate IDs rejected. |
| `model_id` / `model_checkpoint` | str | required / optional | Provenance of weights. |
| `dataset_id` / `dataset_version` | str | required | Versioned evaluation. |
| `seed` | int | >= 0 | Reproducibility. |
| `hardware` / `configuration` | object | required | Full context. |
| `metrics` | object | required | Measured only (`metrics_source="measured"`). |
| `validation_status` | enum | required | See `dynamic_moe_system/validation.py`. |
| `limitations` | list[str] | required | Explicit gaps. |

---

## 4. API & CLI CONTRACTS

| Method | Entry point | Auth / Role | Input | Success | Errors |
| :--- | :--- | :--- | :--- | :--- | :--- |
| CLI | `dmoe-benchmark` | local researcher | model/mode/checkpoint/limit | JSON report + registry | `ValueError`, `TeacherConfigurationError` |
| CLI | `python -m experiments.ablation_study` | local researcher | seeds/limit/output | Measured ablation JSON | `SynthesisError` |
| CLI | `python -m experiments.experiment_real_moe` | local researcher | mode/checkpoint | Provenance + metrics JSON | `ModelProvenanceError`, `FileNotFoundError` |
| API | `SelfEvolvingMoESystem.process_query` | local operator | prompt, `user_feedback: None|True|False` | response + provenance | `TypeError` for invalid feedback |
| API | `SelfEvolvingMoESystem.evaluate_neurogenesis` | local operator | novelty signals | verdict dict | none |
| API | `SelfEvolvingMoESystem.create_specialized_expert` | local operator | domain | creation result | `ValueError` capacity |
| API | `MoEAdapter.add_expert_all_layers` | local operator | none | new index | `SurgeryError` with rollback |
| API | `load_model` | local operator | mode + checkpoint | `LoadedModel` | `ModelProvenanceError`, `UnsafePathError` |

---

## 5. UI DESIGN SYSTEM (`@ui-artisan` CONTRACT)

This repository is a research library/CLI. No web UI is shipped. The interface contract is documentation quality:

- Markdown tables with measured values and explicit limitations.
- Mermaid diagrams for architecture, neurogenesis, training, lifecycle and evaluation.
- No marketing claims without a test path and validation status.
- Spanish usage guide alongside English technical documentation.

---

## 6. SECURITY & INFRASTRUCTURE HARDENING

- **Checkpoint paths:** `resolve_under_root` / `validate_checkpoint_path` reject traversal and paths outside allowed roots.
- **Deserialization:** `safe_torch_load(..., weights_only=True)`; safetensors preferred; remote code disabled.
- **Teacher credentials:** environment/injection only; errors redacted before logging.
- **Integrity:** exact SHA-256 over names, shapes, dtypes and original bytes.
- **Atomicity:** structural snapshots + rollback for add/remove/merge and training.
- **Error handling:** domain exceptions (`SurgeryError`, `ModelProvenanceError`, `TeacherUnavailableError`) instead of silent fallbacks.

---

## 7. ARCHITECTURAL DECISION RECORDS (ADR) & CIRCUIT BREAKER LOG

- **ADR-001:** Separate `synthetic_mode` from `real_model_mode` because random initialisation cannot support real-model claims.
- **ADR-002:** Native Hugging Face fused routers are preserved on load; `DynamicRouterGate` is used for modular adapters. Fused router compatibility is proven by exact weight round-trip.
- **ADR-003:** Multi-layer surgery is transactional because partial expansion leaves an unusable model.
- **ADR-004:** Pruning combines activation frequency with a multi-factor utility score; frequency alone is insufficient.
- **ADR-005:** Validation states are an enum with evidence requirements; reports cannot overclaim.
- **ADR-006:** Experiment metrics are immutable and only `metrics_source="measured"` is accepted.
- **ADR-007:** Synthetic datasets include explicit provenance and never claim real-world generalisation.
- **ADR-008:** Configuration uses Pydantic v2 with `extra="forbid"`; silent key dropping is a data-loss bug.
- **ADR-009:** Inference and evolution are separated by immutable version handles and leases; no global lock is held during training.
- **ADR-010:** Expert artifacts are content-addressed safetensors; genome metadata stores references and hashes, never tensors.
- **ADR-011:** Genome promotion requires a passing recorded evaluation and verified artifacts; lineage is append-only.
- **ADR-012:** Splits require activation substructure plus measured gain and retention; otherwise the model is rolled back.
- **ADR-013:** Pruning uses utility + quarantine cycles; restoration appends the expert and records the index change.
- **ADR-014:** Continual-learning techniques are individually switchable and measured; no "forgetting solved" claim.
- **ADR-015:** Backend capabilities are declared per backend; unsupported operations raise instead of being simulated.
- **ADR-016:** Hash integrity is not authenticity; Ed25519 signatures are optional and unsigned manifests are labelled.
- **ADR-017:** Agents can only propose experiments; governance rejects production mutations and requires humans for high risk.
- **ADR-018:** Distributed claims are limited to a real 2-process gloo smoke, verified shards and planning; no multi-node claim.
- **Circuit Breaker:** No D-MoE 3.0 task reached 3/3 failures; see `.factory/TASKS.md`.
