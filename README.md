# D-MoE 2.0 — Dynamic Modular Mixture of Experts

**Status:** `SYNTHETICALLY_VALIDATED` · **Tests:** 98 passing · **Code security gate:** 0 CRITICAL / 0 HIGH open · **Production-ready claim:** **NOT CLAIMED**

D-MoE 2.0 is a research/engineering framework for extending pre-trained Mixture-of-Experts language models with new experts, verified incremental training, adaptive routing, and auditable experiment records.

> **Honesty first.** This repository contains working implementations and reproducible synthetic experiments. It does **not** contain a validated real-LLM improvement. The measured ablation on a tiny random `Qwen2-MoE`/synthetic model shows **no specialization gain**, and the reports say so. See [Results](#14-results) and [`FINAL_DMOE_2.0_REPORT.md`](FINAL_DMOE_2.0_REPORT.md).

---

## 0. Correcciones y mejoras de esta versión

Esta versión corrige los defectos críticos del prototipo anterior y añade capacidad verificable. Las afirmaciones antiguas que no estaban respaldadas por evidencia han sido retiradas.

### Correcciones críticas
- **Modo real vs. sintético:** `real_model_mode` exige un checkpoint preentrenado local, verifica sus pesos con fingerprint exacto y registra procedencia; `synthetic_mode` queda etiquetado como pesos aleatorios. Ya no se presenta un modelo inicializado aleatoriamente como “real”.
- **Ablación sin métricas inventadas:** eliminado `spec_gain = 0.05`; las seis variantes se miden con seed y dataset versionado. Los resultados negativos se publican.
- **Certificación retirada:** `FINAL_VALIDATION_REPORT.md` ya no declara `CERTIFIED`; el estado máximo honesto es `SYNTHETICALLY_VALIDATED`.
- **CI y packaging:** `pyproject.toml` real, `requirements.txt` válido, workflow que instala y ejecuta lint, mypy, tests y pipeline raíz.
- **Teacher real vs. mock:** interfaces separadas; `ProductionTeacher` con timeout, reintentos, rate limit y validación; nunca cae silenciosamente a respuestas sintéticas.
- **Evaluación correcta:** tokenización de una sola pasada, máscara exclusiva de tokens objetivo, loss y perplejidad ponderadas por tokens, hooks liberados con `finally`.
- **Integridad y atomicidad:** hash SHA-256 exacto (nombre, shape, dtype, bytes), cirugía multícapa transaccional y rollback completo, round-trip de routers.
- **Buffer y registros:** sin mutación de entradas, deduplicación por contenido, bloqueo y escritura atómica; `ExperienceRecord` v3 sin calidad/validación inventadas.
- **Feedback tri-estado:** `None` = sin feedback, `True` = positivo, `False` = negativo explícito.
- **Seguridad:** rechazo de path traversal/raíces no permitidas, safetensors preferente, `torch.load(weights_only=True)`, redacción de secretos y tests de regresión.

### Mejoras nuevas
- Neurogénesis con histéresis, evidencia mínima y límites de capacidad.
- Motor de aprendizaje continuo con EWC, replay, destilación y métricas de olvido.
- Routing adaptativo con top-k dinámico, calibración y comparación de políticas.
- Ciclo de vida de expertos con estados válidos y recuperación desde checkpoint.
- Consolidación con detección de redundancia, validación y rollback.
- Planificación de ejecución CPU/CUDA sin asumir GPU.
- Registro inmutable de experimentos con seeds, datasets, hardware y limitaciones.
- Datasets versionados con splits disjuntos, deduplicación y control de contaminación.
- Documentación de seguridad, threat model, specs por funcionalidad y matriz final de estado.

Ver [`CHANGELOG.md`](CHANGELOG.md), [`FINAL_DMOE_2.0_REPORT.md`](FINAL_DMOE_2.0_REPORT.md) y [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).


---

## 1. What is this project?

D-MoE (Dynamic Modular Mixture of Experts) is an architecture-and-tooling layer that aims to:

1. Load a pre-trained MoE checkpoint.
2. Detect when the model is under-specialised.
3. Create a new expert only when evidence justifies it.
4. Initialize the expert via transfer (fresh or clone+noise).
5. Train only the new expert + router row while protecting base weights.
6. Integrate the expert into routing with a confidence gate.
7. Measure retention and specialization with token-weighted metrics.
8. Avoid catastrophic forgetting with EWC/replay/distillation building blocks.
9. Detect redundant experts and merge/prune safely.
10. Retire and recover experts from checkpoints.
11. Save/restore complete router + expert state.
12. Adapt execution to CPU/CUDA memory budgets.

The project prioritizes **verifiability and modularity** over benchmark size.

---

## 2. Problem it solves

Naively adding an expert to a pre-trained MoE can:
- destroy base knowledge through weight drift,
- leave the model structurally inconsistent after a partial failure,
- produce experts that are never routed to,
- silently evaluate the wrong tokens,
- report improvements that were hardcoded or produced by mocks,
- create an expert for every unusual input.

D-MoE 2.0 addresses these failure modes with explicit modes, exact integrity checks, transactional surgery, token-weighted evaluation, utility-aware pruning and evidence-gated validation states.

---

## 3. Technical vision

- **Adapters over rewrites.** Modular and fused MoE layouts share one topology contract.
- **Transactions over best effort.** Structural changes are all-or-nothing.
- **Evidence over claims.** Every result carries dataset/seed/hardware/provenance and a maximum honest validation state.
- **Real isolation over wishful freezing.** Frozen rows are physically separated where possible; fused tensors use masked gradients, zero weight decay and an exact integrity gate.
- **Scientific honesty over impressive tables.** Negative results are preserved.

---

## 4. Architecture

```mermaid
flowchart TB
    subgraph Control Plane
        CFG[Config Manager]
        VAL[Validation States]
        REG[Experiment Registry]
    end
    subgraph Model Integration
        LOAD[Loader: synthetic / real]
        CAP[Capability Registry]
        ADP[Adapters: modular / fused / Qwen / Mixtral]
    end
    subgraph Dynamic Experts
        NEU[Neurogenesis]
        LIFE[Lifecycle Manager]
        CONS[Consolidation]
    end
    subgraph Learning
        ROUTE[Adaptive Router]
        TRAIN[Transactional Trainer]
        CL[Continual Learning: EWC / Replay / Distill]
    end
    subgraph Data & Science
        DATA[Versioned Datasets]
        BUF[Transactional Buffer]
        EVAL[Token-weighted Evaluator]
        METRICS[Benchmark Engine]
    end
    CFG --> LOAD --> ADP
    ADP --> NEU --> LIFE --> CONS
    ADP --> ROUTE --> TRAIN
    CL --> TRAIN
    DATA --> BUF --> TRAIN
    TRAIN --> EVAL --> METRICS --> REG
    VAL --> METRICS
```

### Module map

| Layer | Module | Responsibility |
| :--- | :--- | :--- |
| Model integration | `dynamic_moe_system/adapters.py` | Topology, atomic surgery, router persistence, exact base fingerprint |
| Model integration | `model_integration/loader.py` | Explicit synthetic/real mode + provenance |
| Dynamic experts | `neurogenesis/` | Specialization analysis, hysteresis, factory, registry |
| Routing | `routing/` | Dynamic top-k, calibration, policy comparison |
| Learning | `autonomous_trainer.py` | Snapshot → surgery → train → validate → commit/rollback |
| Learning | `continual_learning/` | EWC, replay, distillation, forgetting metrics |
| Lifecycle | `lifecycle/` | State machine + reversible checkpoints |
| Consolidation | `consolidation/`, `moe_consolidator.py` | Redundancy detection, safe merge/prune |
| Data | `telemetry_and_buffer.py`, `benchmarks/dataset_registry.py` | Evidence-based records, versioned splits, atomic buffer |
| Science | `benchmarks/evaluator.py`, `experiment_registry.py` | Weighted loss/PPL, immutable experiment records |
| Safety | `security/`, `persistence/integrity.py` | Safe paths/loaders, exact byte fingerprints |

---

## 5. How it works

### 5.1 Neurogenesis flow

```mermaid
flowchart LR
    Q[Task / query] --> S[Novelty score]
    S --> E{Evidence >= min?}
    E -- no --> WAIT[Keep observing]
    E -- yes --> H{Streak >= patience?}
    H -- no --> WAIT
    H -- yes --> C{Capacity available?}
    C -- no --> BLOCK[Block creation]
    C -- yes --> F[Atomic expert creation]
    F --> I[Initialize: fresh / clone+noise]
    I --> R[Register expert]
    R --> T[Train + validate]
    T --> A[Activate in router]
```

### 5.2 Transactional training flow

```mermaid
flowchart TD
    B[Buffer >= threshold] --> SNAP[Snapshot structure + tensors + config]
    SNAP --> ADD[Atomic N -> N+1]
    ADD --> FR[Freeze base + exact integrity snapshot]
    FR --> TR[Token-weighted training]
    TR --> NAN{NaN/Inf/divergence?}
    NAN -- yes --> RB[Rollback]
    NAN -- no --> INT{Base bytes unchanged?}
    INT -- no --> RB
    INT -- yes --> REG{Validation regression?}
    REG -- yes --> RB
    REG -- no --> CK[Save checkpoint + metadata]
    CK --> CLR[Clear buffer]
```

### 5.3 Expert lifecycle

```mermaid
stateDiagram-v2
    [*] --> CREATED
    CREATED --> INITIALIZED
    INITIALIZED --> TRAINING
    TRAINING --> EVALUATING
    EVALUATING --> ACTIVE
    ACTIVE --> FROZEN
    FROZEN --> ACTIVE
    ACTIVE --> MERGING
    MERGING --> ACTIVE
    ACTIVE --> PRUNING
    PRUNING --> RETIRED
    RETIRED --> RECOVERABLE
    RECOVERABLE --> ACTIVE
```

### 5.4 Evaluation flow

```mermaid
flowchart LR
    DS[Versioned split] --> TOK[Single-pass tokenization]
    TOK --> MASK[Target-only mask]
    MASK --> NLL[Sum NLL / target tokens]
    NLL --> PPL[exp weighted mean NLL]
    NLL --> CMP[Retention / specialization]
    CMP --> REC[Immutable ExperimentRecord]
    REC --> STATUS[Evidence-gated validation status]
```

---

## 6. Installation

Python 3.10–3.12 is supported. CPU-only is fully supported.

```bash
git clone https://github.com/murdok1982/Autonomous-D-MoE-Architecture-Implementation.git
cd Autonomous-D-MoE-Architecture-Implementation

# Recommended: CPU wheel for CI/servers
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Package + dev tools
pip install -e ".[dev]"
```

Optional extras:

```bash
pip install -e ".[teacher]"     # ProductionTeacher (OpenAI SDK)
pip install -e ".[gpu]"         # accelerate for multi-device
pip install -e ".[experiments]" # pyarrow / future Parquet backend
```

---

## 7. Dependencies

| Package | Constraint | Why |
| :--- | :--- | :--- |
| `torch` | `>=2.2` | Tensor surgery, autograd, CPU/CUDA |
| `transformers` | `>=4.44,<6` | Real MoE adapters and checkpoint I/O |
| `pydantic` | `>=2.6,<3` | Strict records and teacher schemas |
| `psutil` | `>=5.9` | RAM/VRAM profile |
| `safetensors` | `>=0.4` | Code-free weight persistence |
| `numpy` | `>=1.24` | Exact byte views for hashing |

No MLflow, PEFT, TRL or Docker dependency is introduced without an implemented use case. See [`specs/00-audit/DEPENDENCY_AUDIT.md`](specs/00-audit/DEPENDENCY_AUDIT.md).

---

## 8. Configuration

Configuration is typed (`dynamic_moe_system/config.py`) and can be loaded from JSON:

```python
from dynamic_moe_system.config import MoESystemConfig

config = MoESystemConfig.load_json("configs/routing/adaptive.json")
print(config.neurogenesis.create_threshold)  # 0.7
```

Examples:
- [`configs/models/synthetic_qwen_small.json`](configs/models/synthetic_qwen_small.json)
- [`configs/training/cpu_small.json`](configs/training/cpu_small.json)
- [`configs/routing/adaptive.json`](configs/routing/adaptive.json)
- [`configs/hardware/cpu_default.json`](configs/hardware/cpu_default.json)

Key mode distinction:

```python
from dynamic_moe_system.model_integration import ModelMode, load_model

# Synthetic: random weights, clearly labelled.
loaded = load_model(ModelMode.SYNTHETIC)

# Real: requires a local pretrained checkpoint.
# loaded = load_model(ModelMode.REAL, model_id_or_path="./checkpoints/qwen-moe")
```

---

## 9. Quick example

```bash
python examples/synthetic_pipeline.py
```

```python
from dynamic_moe_system.config import MoESystemConfig
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient

system = SelfEvolvingMoESystem(
    model=loaded.model,
    tokenizer=loaded.tokenizer,
    config=MoESystemConfig(),
    teacher_client=FrontierTeacherClient(mock_mode=True),
    mode="synthetic",
)

result = system.process_query(
    prompt="How do I optimise a CUDA reduction kernel?",
    user_feedback=None,  # None = no feedback; False = explicit negative
)
print(result["source"], result["teacher_provenance"], result["training_triggered"])
```

---

## 10. Model integration

| Architecture | Adapter | Status | Evidence |
| :--- | :--- | :--- | :--- |
| Synthetic modular (`ModuleList`) | `ModularMoEAdapter` | Implemented + tested | `test_pipeline.py`, `tests/unit/test_tensor_surgery.py` |
| Qwen2-MoE (fused 3D) | `Qwen2MoeAdapter` | Implemented + tiny-config tested | `tests/integration/test_router_roundtrip.py`, `tests/test_real_moe_adapter.py` |
| Mixtral (fused 3D) | `MixtralAdapter` | Implemented; tiny-config test | `tests/integration/test_adapter_capabilities.py` |
| Arbitrary HF MoE | capability registry | Requires explicit evidence before claim | `model_integration/capabilities.py` |

Compatibility limitations:
- Only local checkpoints by default (`local_files_only=True`).
- `trust_remote_code=False`.
- No production-scale checkpoint was loaded in this environment.
- Fused routers keep their native class; modular routers use `DynamicRouterGate`.

---

## 11. Training experts

- Surgery is atomic across all MoE layers.
- Base knowledge is frozen where possible; fused tensors use masked gradients + zero weight decay.
- The base fingerprint is exact (name/shape/dtype/bytes) and checked before commit.
- Training is token-weighted and transactional.
- Rollback occurs on NaN/Inf, divergence, integrity mismatch, or validation regression.
- Checkpoints include adapter metadata for router restoration.

```bash
python -m experiments.experiment_real_moe --mode synthetic --limit 6
# real mode:
# python -m experiments.experiment_real_moe --mode real_model --checkpoint ./checkpoints/qwen
```

---

## 12. Continual learning

| Component | Status | Notes |
| :--- | :--- | :--- |
| EWC | Implemented + unit-tested | Diagonal Fisher, anchor snapshot, penalty. |
| Experience replay | Implemented + unit-tested | Capacity/bytes, dedup, domain-balanced sampling. |
| Distillation | Implemented + unit-tested | Temperature KL, label masking. |
| Forgetting metrics | Implemented + unit-tested | Forgetting, BWT, FWT (loss convention). |
| Automatic trainer integration | **Experimental / not default** | Components exist; trainer wiring is tracked as `TD-02`. |

Do not claim “catastrophic forgetting is solved”. The framework provides measurable mechanisms; a real-model comparative study is required.

---

## 13. Benchmarks

```bash
python -m benchmarks.run --model mock_moe --limit 4 --output results/test_run.json
python -m experiments.ablation_study --seeds 1 --limit 4 --output results/ablation_study.json
```

Metrics:
- Quality: token-weighted validation loss, perplexity, target tokens, skipped samples.
- MoE: router entropy, routing confidence, expert utilization, load imbalance.
- Continual: forgetting, BWT, FWT.
- Performance: tokens/sec, latency, RAM, VRAM.
- Statistics: n, mean, std, 95% CI.

Every run is written to `results/experiments.jsonl` as an immutable `ExperimentRecord`.

---

## 14. Results

All results below are **measured** on a synthetic `MockMoEModel` or randomly initialised tiny `Qwen2-MoE` on CPU. Validation status: **`SYNTHETICALLY_VALIDATED`**.

### 14.1 Measured ablation (seed 42, limit 4)

| Variant | Specialized loss | Gain | Retention | Experts |
| :--- | ---: | ---: | ---: | ---: |
| 1 Baseline static | 4.9476 | 0.000000 | 100.00% | 2 |
| 2 Teacher only | 4.9476 | 0.000000 | 100.00% | 2 |
| 3 Dynamic expert | 4.9493 | -0.001754 | 99.91% | 3 |
| 4 Router adaptation | 4.9528 | -0.005207 | 99.79% | 6 |
| 5 Consolidation | 4.9528 | -0.005207 | 99.79% | 6 |
| 6 Full D-MoE | 4.9528 | -0.005207 | 99.79% | 6 |

**Interpretation:** On this tiny synthetic model, adding experts did **not** improve the specialized loss. The teacher-only variant correctly reports zero local-model gain (it does not modify the model). These negative results replace the previous hardcoded `+0.05` claim.

### 14.2 Qwen2-MoE synthetic adaptation (limit 6)

| Metric | Before | After |
| :--- | ---: | ---: |
| General loss | 5.508502 | 5.509405 |
| Specialized loss | 5.557051 | 5.557276 |
| Retention | — | 99.98% |
| Specialization gain | — | -0.000225 |

**Interpretation:** Random-weight Qwen2-MoE has no language ability; this validates wiring and measurement, not model quality.

---

## 15. Limitations

1. **No real pre-trained checkpoint was evaluated.** Real mode is implemented and tested with saved fixtures, but no public production checkpoint was available offline.
2. **Synthetic datasets dominate.** 500+ templated samples per domain validate splits and pipelines; they do not prove generalisation.
3. **Single seed in default runs.** Multi-seed CI exists but was not executed for the recorded results.
4. **No GPU.** CUDA planning is implemented but untested on hardware.
5. **EWC/replay are not automatically applied by the default trainer.**
6. **No human evaluation.**
7. **Fused adapters use shared tensors + masked gradients**, not physically separate expert parameters.
8. **Task-vector merging is not implemented**; consolidation uses interpolation.
9. **No production-readiness claim.** Maximum honest status for the recorded evidence is `SYNTHETICALLY_VALIDATED`.

---

## 16. Roadmap

### Implemented
- Synthetic/real mode separation with provenance.
- Teacher interfaces with explicit failures.
- Atomic multi-layer surgery + rollback.
- Exact base integrity fingerprints.
- Token-weighted evaluation and hook hygiene.
- Versioned datasets with contamination checks.
- Neurogenesis hysteresis/capacity.
- EWC, replay, distillation, forgetting metrics.
- Adaptive routing and policy comparison.
- Lifecycle state machine + recovery.
- Validated consolidation rollback.
- Hardware-aware planning.
- Immutable experiment registry.
- Security hardening and tests.

### Experimental
- Automatic continual-learning integration into the trainer.
- Fused-tensor per-expert parameter splitting.
- `torch.compile` compatibility.
- Parquet experiment backend.
- Multi-seed benchmark workflows.

### Planned
- Real public MoE checkpoint evaluation on GPU.
- Human/LLM-as-judge evaluation (separately labelled).
- Task-vector consolidation with base-reference deltas.
- Distributed multi-GPU execution.
- Published reproducibility report with CI artifacts.

---

## 17. Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md). Non-negotiables:
- No fabricated metrics.
- No mock presented as real.
- Every bug fix includes a regression test.
- Claims must match validation status.
- Run `scripts/verify.sh` before proposing changes.

---

## 18. License

MIT. See [`LICENSE`](LICENSE).

---

## Guía rápida en español

```bash
# 1. Instalar (CPU)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# 2. Verificar
bash scripts/verify.sh

# 3. Experimento sintético (etiquetado como sintético)
python -m experiments.experiment_real_moe --mode synthetic --limit 6

# 4. Modelo real (requiere checkpoint local y tokenizer compatible)
python -m experiments.experiment_real_moe \
  --mode real_model \
  --checkpoint ./checkpoints/mi-modelo-moe
```

Advertencias:
- `user_feedback=None` significa **sin feedback**; `False` significa rechazo explícito.
- Un modelo inicializado aleatoriamente **nunca** se etiqueta como real.
- Los resultados sintéticos no demuestran mejora en modelos de producción.
- El estado máximo de los resultados incluidos es `SYNTHETICALLY_VALIDATED`.
