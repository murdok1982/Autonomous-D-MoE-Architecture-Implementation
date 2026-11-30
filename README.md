# D-MoE 3.0 — Autonomous Dynamic Mixture of Experts

**Status:** `SYNTHETICALLY_VALIDATED` · **Tests:** 169 passing + 2 skipped (CUDA-gated) · **Security:** adversarial audit PASS (0 CRITICAL / 0 HIGH open; code gate) · **Production-ready claim:** **NOT CLAIMED**

D-MoE 3.0 is a research and engineering platform for building, evolving, evaluating and serving dynamic Mixture-of-Experts models. It adds a persistent **Expert Genome**, reversible evolution operations, integrated continual learning, advanced routing, a **zero-downtime inference/evolution split**, a multi-level expert memory manager, provenance/security controls, observability, a read-only dashboard, and real distributed prerequisites.

> **Honesty first.** The repository contains working implementations and reproducible **synthetic** experiments. It does **not** contain a validated real-LLM improvement. The measured 3-seed study on a tiny synthetic model shows **no specialization gain**; that negative result is published below. No GPU, live vLLM engine, multi-node run or real pre-trained MoE checkpoint was evaluated in this environment.

---

## 1. What changed in 3.0

| Area | D-MoE 3.0 implementation | Evidence |
| :--- | :--- | :--- |
| Configuration | Pydantic v2 strict, unknown keys rejected, ranges/cross-field checks, schema v1/v2→v3 migration | `tests/unit/test_config_strict.py` |
| Validation | Independent holdout required for verified status; train/validation leakage detection; no train-as-val fallback | `tests/integration/test_continual_trainer.py` |
| Continual learning | Online EWC, stratified replay, KD/LwF, diagonal gradient projection, drift/boundary detection, all wired into the trainer | `tests/integration/test_continual_trainer.py` |
| Expert identity | Expert Genome, safetensors artifacts with SHA-256, lineage DAG, revisions, lifecycle and rollback | `tests/unit/test_expert_genome.py` |
| Evolution | Bounded reversible mutation, activation-clustering split with gain gate, utility + quarantine pruning, meta-learning bandit | `tests/unit/test_evolution_operations.py` |
| Consolidation | Activation/functional signatures, Fisher-weighted merge, validation + rollback | `tests/unit/test_consolidation_strategies.py` |
| Routing | Top-k, hierarchical, load-aware, confidence-aware, domain-aware, multi-objective adaptive; health/fallback | `tests/unit/test_routing_strategies.py` |
| Runtime | Immutable version handles, request leases, shadow mode, atomic promotion, draining, rollback | `tests/integration/test_zero_downtime_runtime.py` |
| Memory | L1/L2/L3 byte-budgeted tiers with real safetensors persistence, LRU/LFU/hybrid, leased-expert protection | `tests/unit/test_memory_manager.py` |
| Security | Artifact manifests, optional Ed25519 signatures, model registry approvals/deployment history, secret scan, SBOM | `tests/security/test_provenance_registry.py` |
| Observability | Counters/gauges/histograms, Prometheus exposition, structured redacted logs, traces, snapshot, dashboard | `tests/unit/test_observability_dashboard.py` |
| Distributed | Real 2-process gloo smoke, verified sharded checkpoints, placement planner (execution not claimed) | `tests/integration/test_distributed_prereqs.py` |
| Research agents | 8 proposal-only agents, governance rejection, experiment specs, digital twin labelled SIMULATED | `tests/unit/test_intelligence.py` |
| Science | Multi-seed protocol, reproducibility manifest, 95% CI, Markdown report | `tests/scientific/test_protocol.py` |

---

## 2. Architecture

```mermaid
flowchart TB
    subgraph Control Plane
        POLICY[PromotionPolicy]
        REG[Model Registry]
        CTRL[ZeroDowntimeController]
        AUDIT[Hash-chained Event Bus]
    end
    subgraph Inference Plane
        PLANE[InferencePlane]
        ACTIVE[Active Version]
        LEASES[Request Leases]
        SHADOW[Shadow Mode]
    end
    subgraph Evolution Plane
        GENOME[Expert Genome]
        EVO[Evolution Engine]
        CL[Continual Learning]
        TRAIN[Candidate Trainer]
    end
    subgraph Memory
        L1[L1 Device]
        L2[L2 Host]
        L3[L3 Disk]
    end
    subgraph Observability
        METRICS[Metrics / Traces]
        DASH[Dashboard API]
    end
    CTRL --> GENOME --> EVO --> TRAIN
    TRAIN --> CL
    CTRL --> POLICY --> REG
    PLANE --> ACTIVE --> LEASES
    LEASES --> SHADOW
    CTRL --> PLANE
    EVO --> L1 --> L2 --> L3
    PLANE --> METRICS --> DASH
    REG --> AUDIT
    EVO --> AUDIT
```

### 2.1 Plane separation

| Plane | Responsibility | Module |
| :--- | :--- | :--- |
| Inference Plane | Serve the active version; acquire/release leases; shadow candidates; never mutate active weights | `runtime/inference.py` |
| Evolution Plane | Create/split/mutate/prune/consolidate candidates; train isolated copies | `evolution/`, `autonomous_trainer.py` |
| Control Plane | Promotion policy, approvals, version swap, rollback, audit | `runtime/controller.py`, `core/policies.py`, `security/model_registry.py` |
| Observability Plane | Metrics, logs, traces, snapshots, dashboard | `observability/`, `dashboard/`, `core/events.py` |

### 2.2 Zero-downtime flow

```text
ACTIVE MODEL ───────────────► INFERENCE (leases)
     │
     └── deep copy ──► CANDIDATE ──► TRAIN (isolated)
                                      │
                                      ▼
                              SHADOW COMPARISON
                                      │
                                      ▼
                              PROMOTION POLICY
                                │           │
                              FAIL        PASS
                                │           │
                           ARCHIVE      ATOMIC SWAP
                                            │
                                      OLD DRAINING
                                            │
                                      SAFE ARCHIVE
```

Real guarantees (torch/Python backend):

- Active model object is not mutated by the runtime; candidates are deep copies.
- Promotion is one pointer swap under a lock; in-flight requests keep their version via leases.
- Retired versions archive only after leases reach zero.
- Rollback restores the previous retained version.
- Candidate fingerprint is re-verified before promotion; in-place mutation is rejected.
- Not guaranteed for CUDA graphs or vLLM; see `runtime/backends.py`.

---

## 3. Installation

Python 3.10–3.12. CPU-only is fully supported.

```bash
git clone https://github.com/murdok1982/Autonomous-D-MoE-Architecture-Implementation.git
cd Autonomous-D-MoE-Architecture-Implementation

pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# Optional Ed25519 signatures
pip install -e ".[security]"
```

Optional extras: `.[teacher]` (OpenAI SDK), `.[gpu]` (accelerate), `.[experiments]` (pyarrow), `.[security]` (cryptography).

---

## 4. Quick start

### 4.1 Closed-loop synthetic pipeline

```bash
python examples/synthetic_pipeline.py
```

### 4.2 Zero-downtime demonstration (measured)

```bash
python -m experiments.zero_downtime_demo
```

Measured output in this environment: baseline loss `4.990909`, candidate after `1.790374`, **over 100 requests served during training**, active fingerprint unchanged, promotion PASS, rollback OK. Model and data are synthetic.

### 4.3 Multi-seed scientific protocol

```bash
python -m experiments.protocol_demo --seeds 3
# writes results/protocol_demo.json and results/BENCHMARK_REPORT.md
```

### 4.4 Dashboard

```bash
# Generate a snapshot from your control plane (see API_REFERENCE.md) then:
dmoe dashboard --snapshot ./logs/system_snapshot.json --port 8765
# open http://127.0.0.1:8765
```

The dashboard is read-only, binds to localhost by default and sends a restrictive CSP.

### 4.5 Distributed smoke (real processes)

```bash
python -m dynamic_moe_system.distributed.smoke --world-size 2 --output /tmp/dist.json
```

### 4.6 Configuration

```python
from dynamic_moe_system.config import MoESystemConfig

config = MoESystemConfig.load_json("configs/routing/adaptive.json")
print(config.runtime.backend, config.continual.enable_ewc)
```

Unknown keys raise a readable `ConfigError`; legacy documents are migrated to schema 3.

---

## 5. Measured results (synthetic, 3 seeds)

Protocol: `MockMoEModel` (2 layers, random init), synthetic versioned data, CPU, 8 test rows, seeds 42/43/44. Source: `results/protocol_demo.json`, `results/BENCHMARK_REPORT.md`.

| Variant | Specialized loss | Retention | Specialization gain | Experts |
| :--- | ---: | ---: | ---: | ---: |
| 1 Baseline static | 5.003791 ± 0.082341 | 100.000% | 0.000000 ± 0.000000 | 2 |
| 3 Dynamic expert | 5.004219 ± 0.082951 | 99.983% | -0.000428 ± 0.002734 | 3 |
| 6 Full D-MoE | 5.004873 ± 0.083341 | 99.957% | -0.001081 ± 0.006129 | 6 |

**Interpretation:** adding experts did not improve specialized loss on this tiny random model; differences are within noise. This is a wiring/measurement validation, **not** evidence of real-LLM improvement. Negative results are preserved deliberately.

The fast ablation (1 seed) in `results/ablation_study.json` is also available; its numbers are superseded by the 3-seed protocol for comparative claims.

---

## 6. Expert Genome & evolution

- **Identity:** `expert_id`, parents, generation, architecture, specialization, artifact references, provenance.
- **Artifacts:** safetensors + SHA-256 + size + tensor count. Metadata never embeds tensors.
- **Lifecycle:** `CREATED → TRAINING → CANDIDATE → SHADOW_VALIDATION → APPROVED → ACTIVE → DEGRADED/ARCHIVED/ROLLED_BACK`.
- **Promotion rule:** APPROVED/ACTIVE requires a passing evaluation and verified artifacts.
- **Lineage:** append-only DAG with cycle detection; ancestors/descendants.
- **Revisions:** registry retains snapshots; rollback restores metadata (artifacts are immutable).

```python
from dynamic_moe_system.expert_genome import (
    ExpertGenomeManager, GenomeRegistry, ExpertArtifactStore,
)
from dynamic_moe_system.adapters import get_moe_adapter

manager = ExpertGenomeManager(
    GenomeRegistry("./checkpoints/genome_registry.json"),
    ExpertArtifactStore("./checkpoints/experts"),
)
genome = manager.register_creation(get_moe_adapter(model), expert_index=2, domain="code")
manager.record_evaluation(genome.expert_id, "holdout-v1", "1.0", {"loss": 2.1}, passed=True)
manager.transition(genome.expert_id, "CANDIDATE", "trained")
manager.transition(genome.expert_id, "APPROVED", "evaluated")
manager.transition(genome.expert_id, "ACTIVE", "serving")
```

Evolution operations:

| Operation | Gate | Reversibility |
| :--- | :--- | :--- |
| Create | evidence + capacity | archive + lineage |
| Split | activation clustering separation + measured gain + retention | full structural rollback |
| Mutate | bounded relative delta | exact tensor snapshot |
| Prune | utility + N quarantine cycles + archive | functional restore (index may change) |
| Consolidate | functional/Fisher similarity + quality tolerance | structural rollback |

Pruning never deletes based on low frequency alone: rare-domain experts get a protection bonus, and foundational experts (0,1) are protected.

---

## 7. Continual learning

| Technique | Implementation | Switch |
| :--- | :--- | :--- |
| Online EWC | Diagonal Fisher, anchor, decayed merge across tasks | `continual.enable_ewc` |
| Experience replay | Bounded, deduplicated, domain-balanced, memory budget | `continual.enable_replay` |
| Knowledge distillation | Temperature KL, label masking | `continual.enable_distillation` |
| Learning without Forgetting | Frozen pre-update teacher snapshot | `continual.enable_lwf` |
| Gradient projection | **Diagonal importance attenuation** (not full GPM; documented approximation) | `continual.enable_gradient_projection` |
| Task boundary / drift | EWMA loss shift and activation cosine drift | thresholds |
| Forgetting metrics | Forgetting, BWT, FWT on task loaders | trainer `task_loaders` |

The trainer **never** reuses training samples as validation. With no independent holdout it commits with `validation_status="UNVERIFIED_NO_HOLDOUT"`; with `training.require_validation_dataset=True` it blocks before surgery. Identical train/validation content is blocked as leakage.

---

## 8. Routing

Strategies are interchangeable and deterministic given logits/state:

- `top_k`, `hierarchical`, `load_aware`, `confidence_aware`, `domain_aware`, `adaptive`.
- Multi-objective score: expected quality minus latency, cost, uncertainty and imbalance weights.
- `RoutingHealthMonitor` detects saturation, under-utilization and collapse; fallback is explicit and recorded.
- Weights are calibration parameters, **not** universal optima. The repository does not provide a tuned production calibration.

---

## 9. Memory hierarchy

| Tier | Storage | Policy |
| :--- | :--- | :--- |
| L1 | in-process device/host tensor budget | LRU/LFU/hybrid eviction |
| L2 | host cache (byte-budgeted) | demotion before disk |
| L3 | safetensors on disk | reload with exact content |
| L4 | persistent artifacts/checkpoints | external storage (documented, not managed) |

Leased experts cannot be evicted; oversized experts are rejected with `MemoryPressureError`. On a CPU-only host L1 is a byte-budgeted CPU tier; no VRAM claim is made.

---

## 10. Security & provenance

- Path traversal rejection and safe checkpoint suffixes.
- `torch.load(..., weights_only=True)`; safetensors preferred.
- Exact SHA-256 over names/shapes/dtypes/bytes for parameter fingerprints.
- Artifact manifest: per-file hash, size, canonical manifest hash.
- Optional Ed25519 signatures; unsigned manifests are labelled `unsigned`, never “authentic”.
- Model registry: approval requires manifest verification + tests + clean security counts; promotion requires approval; deployment history and rollback.
- Secret scan and CycloneDX-style SBOM generator.
- `dmoe sbom --output artifacts/sbom.json` fails on detected secrets.
- Dashboard: CSP, `X-Frame-Options: DENY`, `nosniff`, GET-only, `textContent` rendering, localhost default.

See [`SECURITY_AUDIT.md`](SECURITY_AUDIT.md) and [`specs/security/THREAT_MODEL.md`](specs/security/THREAT_MODEL.md).

---

## 11. Distributed prerequisites (honest scope)

Implemented and tested:

- Real 2-process `gloo` all-reduce + all-gather smoke.
- Sharded safetensors checkpoint save/load with per-tensor digest verification.
- Expert placement planner with balance score and explicit `PLANNED_NOT_EXECUTED` scope.

**Not implemented / not claimed:** multi-GPU training, multi-node training, expert-parallel inference, expert migration, live vLLM execution. `runtime/vllm_adapter.py` is capability-gated and never fabricates an engine.

---

## 12. Research agents & digital twin

Eight agents (architecture, evolution, training, continual, routing, validation, security, resources) analyze metrics and emit **proposals with experiment specs**. A governance agent rejects production mutations and flags human-only actions (credential rotation, signing keys). Agents cannot promote models, delete data or alter evaluation criteria.

The digital twin simulates topology/memory/routing changes and labels every output `SIMULATED`/`ESTIMATED`; it reports no quality estimate. Failure scenarios are labelled as design scenarios, not fault-injection results.

---

## 13. Repository map

| Layer | Path |
| :--- | :--- |
| Config | `dynamic_moe_system/config.py` |
| Core policies/events | `dynamic_moe_system/core/` |
| Genomes | `dynamic_moe_system/expert_genome/` |
| Evolution | `dynamic_moe_system/evolution/` |
| Continual learning | `dynamic_moe_system/continual_learning/` |
| Routing | `dynamic_moe_system/routing/` |
| Consolidation | `dynamic_moe_system/consolidation/` |
| Runtime | `dynamic_moe_system/runtime/` |
| Memory | `dynamic_moe_system/runtime/memory.py` |
| Security | `dynamic_moe_system/security/` |
| Observability | `dynamic_moe_system/observability/` |
| Dashboard | `dynamic_moe_system/dashboard/` |
| Distributed | `dynamic_moe_system/distributed/` |
| Agents/twin | `dynamic_moe_system/intelligence/` |
| Benchmarks | `benchmarks/` |
| Experiments | `experiments/` |
| Specs | `specs/` |

---

## 14. Verification

```bash
bash scripts/verify.sh
```

Equivalent gates:

```bash
ruff check dynamic_moe_system benchmarks experiments tests
mypy dynamic_moe_system/model_integration dynamic_moe_system/security \
     dynamic_moe_system/persistence dynamic_moe_system/teachers \
     dynamic_moe_system/continual_learning dynamic_moe_system/expert_genome \
     dynamic_moe_system/evolution dynamic_moe_system/runtime \
     dynamic_moe_system/observability dynamic_moe_system/validation.py \
     dynamic_moe_system/tokenization.py benchmarks --ignore-missing-imports
pytest tests/ -q
python test_pipeline.py
python -m experiments.protocol_demo --seeds 3
python -m dynamic_moe_system.distributed.smoke --world-size 2
```

Current environment result: **169 passed**, 2 skipped (CUDA-gated), ruff clean, mypy clean on 54 typed modules, CPU-only.

---

## 15. Limitations (explicit)

1. **No real pre-trained MoE checkpoint was evaluated.** No public checkpoint was available offline and no large download was authorized.
2. **No GPU was available.** CUDA planning exists; the GPU workflow is prepared but has not run here.
3. **No live vLLM engine.** The adapter reports unavailable and never simulates inference.
4. **No multi-node or expert-parallel execution.** Only gloo smoke, sharded checkpoints and placement planning are verified.
5. **Synthetic evidence dominates.** It validates wiring, failure handling and measurement, not language quality.
6. **Three seeds only** in the protocol demo; intervals are normal approximations.
7. **Gradient projection is diagonal attenuation**, not full orthogonal GPM.
8. **Functional restore after pruning changes the expert index** (routers are row-indexed); lineage records it.
9. **Fused adapters use packed tensors + masked gradients**, not physically separate expert parameters.
10. **No human evaluation.**
11. **No production claim.** Maximum honest status for recorded evidence is `SYNTHETICALLY_VALIDATED`.

---

## 16. Roadmap

### Implemented and tested
- Strict config, migrations, independent validation/leakage controls.
- Expert Genome, artifacts, lineage, lifecycle, revisions.
- Reversible evolution + quarantine pruning + meta-learning.
- Functional/Fisher consolidation with rollback.
- Integrated continual learning and advanced routing.
- Zero-downtime runtime with shadow/promotion/rollback and memory hierarchy.
- Provenance, optional signatures, model registry, scanner/SBOM.
- Observability, dashboard, distributed prerequisites, agents, digital twin.
- Multi-seed protocol with CI and negative results.

### Blocked / future work
- Real pre-trained MoE evaluation on GPU (checkpoint + hardware required).
- Live vLLM Expert Parallelism and weight loading.
- Multi-node execution, expert migration, fault recovery at cluster scale.
- `torch.compile` / CUDA Graphs compatibility evidence.
- Full orthogonal gradient projection and task-vector consolidation.
- Human/LLM-as-judge evaluation (separately labelled).

---

## 17. Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Non-negotiables:

- No fabricated metrics; negative results stay.
- No mock/simulation presented as real.
- Every bug fix includes a regression test.
- Claims must match validation status.
- Run `scripts/verify.sh` before proposing changes.

License: MIT. See [`LICENSE`](LICENSE).

---

## Guía rápida en español

```bash
# 1. Instalar (CPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 2. Verificar todo
bash scripts/verify.sh

# 3. Demostración zero-downtime (sintética, medida)
python -m experiments.zero_downtime_demo

# 4. Protocolo multiseed (3 semillas, sintético)
python -m experiments.protocol_demo --seeds 3

# 5. Dashboard de solo lectura
dmoe dashboard --snapshot ./logs/system_snapshot.json

# 6. Smoke distribuido real (2 procesos gloo)
python -m dynamic_moe_system.distributed.smoke --world-size 2
```

Advertencias:

- `user_feedback=None` significa **sin feedback**; `False` significa rechazo explícito.
- Un modelo inicializado aleatoriamente **nunca** se etiqueta como real.
- Los resultados sintéticos no demuestran mejora en modelos de producción.
- El estado máximo de los resultados incluidos es `SYNTHETICALLY_VALIDATED`.
- Sin checkpoint preentrenado, sin GPU y sin vLLM real, no se declara validación de modelo real.
