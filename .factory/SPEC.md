# PROJECT SPECIFICATION (SINGLE SOURCE OF TRUTH)

- **Project Name:** D-MoE 3.0 — Autonomous Dynamic Mixture of Experts
- **Status:** `COMPLETED (RESEARCH RELEASE)`
- **Target Stack:** Python 3.10–3.12 + PyTorch 2.x (CPU/CUDA) + Hugging Face Transformers + Pydantic v2 + Pytest + Ruff + Mypy
- **Last Updated By:** `@architect`

---

## 1. SCOPE & BOUNDARIES

### 1.1 In-Scope (Entregables Obligatorios)
- Auditoría P0 con evidencia ejecutable y estados de validación honestos.
- Separación estricta entre modo sintético y modo modelo real preentrenado.
- Interfaces de teacher separadas (`TeacherInterface`, `MockTeacher`, `ProductionTeacher`).
- Corrección de evaluación (alineación de tokens, loss ponderada, perplejidad correcta, hooks deterministas).
- Persistencia íntegra de routers dinámicos y checkpoints (round-trip).
- Operaciones estructurales atómicas con rollback verificado.
- Integrity fingerprint del modelo base sin conversiones lossy.
- Buffer transaccional, deduplicado, thread-safe y sin mutación de entradas.
- Packaging reproducible (`pyproject.toml`) y CI funcional sin `requirements.txt` fantasma.
- Motor de aprendizaje incremental (EWC, replay, distillation, forgetting).
- Neurogénesis dinámica con umbrales, histéresis y límites.
- Routing adaptativo con balanceo, entropía y comparación de algoritmos.
- Ciclo de vida de expertos con estados, transiciones y recuperación.
- Consolidación con detección de redundancia y rollback.
- Benchmark engine reproducible con seeds, hardware, dataset version y estados.
- Gestión de recursos hardware con fallback CPU real.
- Auditoría de seguridad y documentación profesional.

### 1.2 Out-of-Scope (Exclusiones Explícitas)
- Entrenamiento a escala multi-GPU de modelos de miles de millones de parámetros.
- Descarga automática de checkpoints privados o publicación de artefactos externos.
- Certificación de calidad lingüística humana (requiere evaluación externa).
- Compatibilidad declarada con arquitecturas no cubiertas por tests reales.

---

## 2. USER ROLES & ACCESS MATRIX

| Role | Description | Auth Required | Allowed Resources / Actions |
| :--- | :--- | :--- | :--- |
| `researcher` | Ejecuta experimentos locales/CI | No | Crear expertos, entrenar, evaluar, exportar resultados |
| `operator` | Gestiona checkpoints y ciclo de vida | No (local trust boundary) | Cargar/guardar checkpoints, congelar/retirar/recuperar expertos |
| `teacher_client` | Servicio externo opcional | API key en entorno | Recibir consultas; nunca recibe secretos ni rutas internas |

---

## 3. FUNCTIONAL REQUIREMENTS & ACCEPTANCE CRITERIA

> **Regla para `@qa-verifier`:** Ningún `AC-XX` puede marcarse `[x]` sin un test automatizado o comando de verificación ejecutado con éxito.

### Feature P0.1: Real vs Synthetic Model Mode
- **REQ-01:** El sistema debe distinguir explícitamente `synthetic_mode` y `real_model_mode`, registrar procedencia y rechazar etiquetas de "modelo real" sin checkpoint preentrenado.
  - [x] **AC-01:** **Dado** un checkpoint local válido, **cuando** se carga en `real_model_mode`, **entonces** se verifica que los pesos no son aleatorios (fingerprint reproducible) y la procedencia queda registrada.
    - *Verification Test:* `tests/unit/test_model_loader.py::test_real_mode_loads_checkpoint_and_records_provenance`
  - [x] **AC-02:** **Dado** `real_model_mode` sin checkpoint, **cuando** se solicita carga, **entonces** se lanza `ModelProvenanceError` y no se genera un informe "real".
    - *Verification Test:* `tests/unit/test_model_loader.py::test_real_mode_requires_checkpoint`

### Feature P0.2: Teacher Separation
- **REQ-02:** `MockTeacher` solo para tests; `ProductionTeacher` con timeout, reintentos, rate limit, validación y provenance; nunca presentar mock como teacher externo.
  - [x] **AC-03:** **Dado** `MockTeacher`, **cuando** destila, **entonces** la respuesta tiene `provenance="mock"` y `is_synthetic=True`.
    - *Verification Test:* `tests/unit/test_teachers.py::test_mock_teacher_is_labeled_synthetic`
  - [x] **AC-04:** **Dado** un fallo/timeout del teacher real, **cuando** se agotan reintentos, **entonces** se lanza `TeacherUnavailableError` sin fabricar respuestas sintéticas.
    - *Verification Test:* `tests/unit/test_teachers.py::test_production_teacher_does_not_fall_back_to_synthetic`

### Feature P0.3: Real Ablation Metrics
- **REQ-03:** El ablation study no puede contener ganancias hardcodeadas; cada variante mide métricas reales con seed, dataset y configuración persistidos.
  - [x] **AC-05:** **Dado** el ablation runner, **cuando** se ejecuta, **entonces** cada resultado incluye `seed`, `dataset_version`, `metrics_source="measured"` y no existe `spec_gain` constante.
    - *Verification Test:* `tests/scientific/test_ablation_measured.py::test_ablation_results_are_measured_and_versioned`

### Feature P0.4: Honest Validation States
- **REQ-04:** Estados `NOT_TESTED`…`PRODUCTION_READY` con requisitos y evidencia; informes deben declarar modelo, dataset, hardware, limitaciones.
  - [x] **AC-06:** **Dado** un resultado sintético, **cuando** se clasifica, **entonces** máximo estado permitido es `SYNTHETICALLY_VALIDATED`.
    - *Verification Test:* `tests/unit/test_validation_status.py::test_synthetic_cannot_be_marked_real`

### Feature P0.5: Versioned Datasets & Splits
- **REQ-05:** Datasets con train/val/test, deduplicación, control de contaminación, versión y provenance; sintéticos etiquetados.
  - [x] **AC-07:** **Dado** un dataset construido, **cuando** se valida, **entonces** no hay solapamiento train/test, no hay duplicados y existe `version`/`content_hash`.
    - *Verification Test:* `tests/unit/test_datasets.py::test_dataset_splits_are_disjoint_and_deduplicated`

### Feature P0.6: Tri-state Feedback
- **REQ-06:** `user_feedback` debe ser `None` (sin feedback), `True` (positivo), `False` (negativo explícito); ausencia no equivale a rechazo.
  - [x] **AC-08:** **Dado** `user_feedback=None`, **cuando** se calcula novelty, **entonces** no se aplica veto; con `False` sí.
    - *Verification Test:* `tests/unit/test_feedback_semantics.py`

### Feature P0.7: Evidence-based ExperienceRecord
- **REQ-07:** Sin defaults de calidad alta ni validación positiva; procedencia obligatoria y estado pendiente por defecto.
  - [x] **AC-09:** **Dado** un registro sin evidencia, **cuando** se crea, **entonces** `validated` es `False`, `quality_score` es `None` y `teacher`/`provenance` son explícitos.
    - *Verification Test:* `tests/unit/test_experience_record.py`

### Feature P0.8/P0.9: Correct Loss & Hook Hygiene
- **REQ-08:** Tokenización única, máscara robusta, loss y PPL ponderadas por tokens objetivo, sin suposiciones de offsets; hooks liberados con `try/finally`.
  - [x] **AC-10:** **Dado** respuestas de distinta longitud, **cuando** se evalúa, **entonces** la loss global coincide con la NLL ponderada por tokens y la PPL se deriva de ella.
    - *Verification Test:* `tests/unit/test_evaluator_loss.py`
  - [x] **AC-11:** **Dado** una excepción durante la evaluación, **cuando** termina, **entonces** no quedan hooks registrados.
    - *Verification Test:* `tests/unit/test_evaluator_loss.py::test_hooks_removed_on_exception`

### Feature P0.10–P0.13: Integrity & Atomicity
- **REQ-09:** Router round-trip, operaciones all-layers atómicas, fingerprint exacto y buffer robusto.
  - [x] **AC-12:** **Dado** un router dinámico guardado, **cuando** se restaura en nueva instancia, **entonces** pesos y comportamiento coinciden.
    - *Verification Test:* `tests/integration/test_router_roundtrip.py`
  - [x] **AC-13:** **Dado** un fallo inyectado en una capa, **cuando** se expande/elimina en todas las capas, **entonces** el modelo queda exactamente en el estado previo.
    - *Verification Test:* `tests/unit/test_atomic_surgery.py`
  - [x] **AC-14:** **Dado** un parámetro base alterado en 1 bit, **cuando** se verifica integridad, **entonces** el fingerprint cambia.
    - *Verification Test:* `tests/unit/test_integrity.py`
  - [x] **AC-15:** **Dado** un buffer con entradas duplicadas y concurrencia, **cuando** se añaden, **entonces** no muta inputs, no duplica y persiste atómicamente.
    - *Verification Test:* `tests/unit/test_buffer_hardening.py`

### Feature P1–P7: Dynamic Lifecycle
- **REQ-10:** Neurogénesis con histéresis y límites; continual learning con EWC/replay/distillation; routing adaptativo; lifecycle con estados; consolidación con rollback; recursos hardware; adaptadores con capacidades declaradas.
  - [x] **AC-16:** Neurogénesis no crea experto bajo evidencia insuficiente y respeta `max_experts`.
    - *Verification Test:* `tests/unit/test_neurogenesis.py`
  - [x] **AC-17:** EWC genera penalización no negativa y preserva mejor los parámetros importantes en un test controlado.
    - *Verification Test:* `tests/unit/test_continual_learning.py`
  - [x] **AC-18:** Replay buffer muestrea por dominio, deduplica y respeta límite de memoria.
    - *Verification Test:* `tests/unit/test_continual_learning.py`
  - [x] **AC-19:** Forgetting evaluator calcula forgetting/BWT/FWT de forma determinista.
    - *Verification Test:* `tests/unit/test_continual_learning.py`
  - [x] **AC-20:** Routing adaptativo evita colapso en un caso sesgado y reporta entropía/balance.
    - *Verification Test:* `tests/unit/test_adaptive_routing.py`
  - [x] **AC-21:** Lifecycle solo permite transiciones válidas y permite recuperar un experto retirado desde checkpoint.
    - *Verification Test:* `tests/unit/test_lifecycle.py`
  - [x] **AC-22:** Consolidación valida el resultado antes de eliminar originales y hace rollback si empeora.
    - *Verification Test:* `tests/unit/test_consolidation_safety.py`
  - [x] **AC-23:** Resource manager produce un plan CPU funcional y no asume CUDA.
    - *Verification Test:* `tests/unit/test_execution_planner.py`
  - [x] **AC-24:** Adaptadores declaran capacidades y solo afirman compatibilidad tras tests de carga/inferencia/persistencia.
    - *Verification Test:* `tests/integration/test_adapter_capabilities.py`

### Feature P8–P10: Science, Security & Release
- **REQ-11:** Benchmark engine con registro reproducible; seguridad documentada y testeada; CI/packaging funcional.
  - [x] **AC-25:** Cada experimento persiste `experiment_id/timestamp/model/dataset/seed/hardware/config/metrics/status/limitations`.
    - *Verification Test:* `tests/scientific/test_experiment_registry.py`
  - [x] **AC-26:** Carga de checkpoints rechaza path traversal y prefiere safetensors; `torch.load` usa `weights_only=True`.
    - *Verification Test:* `tests/security/test_checkpoint_security.py`
  - [x] **AC-27:** `pip install -e .` funciona, `ruff`/`mypy` no bloquean y CI no referencia archivos inexistentes.
    - *Verification Test:* `.github/workflows/ci.yml`, `pyproject.toml`

---

### Feature 3.0-A: Strict Configuration
- **REQ-30:** Configuration rejects unknown keys, validates ranges/cross-field invariants and migrates legacy schemas explicitly.
  - [x] **AC-28:** Unknown top-level or nested key raises `ConfigError`; v1/v2 documents migrate to schema 3; invalid ranges fail.
    - *Verification Test:* `tests/unit/test_config_strict.py`
- **REQ-31:** Validation datasets are independent; leakage is detected; missing holdout is labelled unverified, never reused.
  - [x] **AC-29:** Trainer with holdout reports `VERIFIED_HOLDOUT`; overlap blocks before surgery; missing holdout reports `UNVERIFIED_NO_HOLDOUT`.
    - *Verification Test:* `tests/integration/test_continual_trainer.py`

### Feature 3.0-B: Expert Genome & Evolution
- **REQ-32:** Persistent expert genome identity, lineage, artifact hashes, lifecycle and revisions.
  - [x] **AC-30:** Artifact tampering is detected; APPROVED/ACTIVE requires a passing evaluation; rollback restores a revision.
    - *Verification Test:* `tests/unit/test_expert_genome.py`
- **REQ-33:** Reversible mutation, evidence-gated splitting, utility-aware pruning with quarantine, and meta-learning selection.
  - [x] **AC-31:** Mutation above the relative-delta limit rolls back; split without substructure is rejected; pruning requires quarantine cycles; restore is functional.
    - *Verification Test:* `tests/unit/test_evolution_operations.py`
- **REQ-34:** Functional consolidation with activation/behavior signatures, Fisher merge and validation rollback.
  - [x] **AC-32:** Dissimilar experts are rejected without mutation; validated Fisher merge removes the redundant expert.
    - *Verification Test:* `tests/unit/test_consolidation_strategies.py`

### Feature 3.0-C: Continual Learning & Routing
- **REQ-35:** Online EWC, replay, KD/LwF and gradient projection are switchable and wired into training.
  - [x] **AC-33:** Training usage counters record LwF/replay/EWC, and forgetting is measured on task loaders.
    - *Verification Test:* `tests/integration/test_continual_trainer.py`
- **REQ-36:** Interchangeable advanced routing with multi-objective scoring, health detection and fallback.
  - [x] **AC-34:** All strategies normalise weights; saturation changes routing; health flags collapse and provides fallback.
    - *Verification Test:* `tests/unit/test_routing_strategies.py`

### Feature 3.0-D: Zero-Downtime Runtime & Memory
- **REQ-37:** Candidate training runs on an isolated copy while inference continues; promotion is atomic with leases and rollback.
  - [x] **AC-35:** At least one request is served during candidate training; active fingerprint is unchanged; old lease drains to ARCHIVED; rollback restores previous.
    - *Verification Test:* `tests/integration/test_zero_downtime_runtime.py`
- **REQ-38:** Multi-level memory manager persists L3 artifacts and evicts only unleased experts.
  - [x] **AC-36:** Round-trip is exact; leased experts raise on eviction; oversized experts are rejected.
    - *Verification Test:* `tests/unit/test_memory_manager.py`
- **REQ-39:** Backend capabilities are declared truthfully; vLLM is optional and never simulated.
  - [x] **AC-37:** CUDA-graph/KV-cache claims are false for eager backend; vLLM without install raises.
    - *Verification Test:* `tests/unit/test_backends_security.py`

### Feature 3.0-E: Security, Observability, Distributed, Agents
- **REQ-40:** Manifest hashes, optional signatures, model registry approvals and rollback.
  - [x] **AC-38:** Tampering fails verification; unsigned is explicit; approval requires tests/security/manifest; promotion requires approval.
    - *Verification Test:* `tests/security/test_provenance_registry.py`
- **REQ-41:** Metrics, structured logs, tracing, snapshot and read-only dashboard with security headers.
  - [x] **AC-39:** Prometheus text/percentiles work; secrets are redacted; dashboard API serves snapshot and emits CSP.
    - *Verification Test:* `tests/unit/test_observability_dashboard.py`
- **REQ-42:** Real 2-process gloo smoke, verified sharded checkpoints and placement planning (execution not claimed).
  - [x] **AC-40:** All-reduce equals expected value in 2 processes; shard corruption is detected; plan is labelled `PLANNED_NOT_EXECUTED`.
    - *Verification Test:* `tests/integration/test_distributed_prereqs.py`
- **REQ-43:** Proposal-only multi-agent research with governance and digital twin evidence labels.
  - [x] **AC-41:** Agents propose experiments but cannot promote/disable security; digital twin labels SIMULATED and no quality field.
    - *Verification Test:* `tests/unit/test_intelligence.py`
- **REQ-44:** Multi-seed protocol with reproducibility manifest, CI and honest reports.
  - [x] **AC-42:** Three seeds produce aggregates/CI; unmeasured metrics are rejected; real mode requires checkpoint.
    - *Verification Test:* `tests/scientific/test_protocol.py`
- **REQ-45:** Runtime capability discovery without architecture assumptions.
  - [x] **AC-43:** Discovery reports layers/experts/format/limitations from inspection.
    - *Verification Test:* `tests/unit/test_model_discovery.py`

### Blocked / Not Claimed (3.0)
- **REQ-46:** Real pre-trained MoE benchmark — BLOCKED: no checkpoint available offline; no download authorized.
- **REQ-47:** CUDA execution evidence — BLOCKED: no GPU in reference environment; GPU workflow prepared, not run.
- **REQ-48:** Live vLLM engine integration — BLOCKED: vLLM not installed; adapter capability-gated, no fake engine.
- **REQ-49:** Multi-node / expert-parallel execution — BLOCKED: only gloo smoke and planning are verified.
- **REQ-50:** Production readiness — BLOCKED by definition: requires human scientific review and operational evidence.

---

## 4. UI/UX & AESTHETIC CONTRACT (`@ui-artisan` Gate)

El núcleo es una librería/CLI científica. Se incluye un dashboard **opcional y de solo lectura** (`dynamic_moe_system/dashboard/`) que consume un snapshot JSON y nunca muta modelos.

- **Visual Direction:** consola de investigación oscura, acento ámbar, tipografía monoespaciada para métricas, sin decoración engañosa.
- **Design Tokens:** definidos como variables CSS (`--bg`, `--surface`, `--accent`, `--teal`, `--danger`, escala de espaciado, radios).
- **Mandatory UI States:** skeleton de carga, estado vacío por panel, banner de error, indicador de conexión Live/Offline.
- **Panels:** Overview, Topology, Lifecycle, Evolution, Continual, Routing, Memory, Models, Security, Observability.
- **Seguridad:** CSP restrictiva, `X-Frame-Options: DENY`, `nosniff`, renderizado DOM con `textContent` (sin `innerHTML` de datos), solo GET, bind local por defecto.
- **Responsiveness & Accessibility:** 375px/768px/1440px, navegación accesible, foco visible, `prefers-reduced-motion`, contraste AA.
- **Headless:** el sistema funciona sin dashboard; el dashboard requiere un snapshot existente.

---

## 5. EDGE CASES & ERROR HANDLING MATRIX

| Scenario | Trigger | Expected System Behavior | Exit / Exception |
| :--- | :--- | :--- | :--- |
| Checkpoint inexistente | `real_model_mode` sin ruta | Rechazo antes de construir modelo | `ModelProvenanceError` |
| Path traversal | `../../etc/passwd` como checkpoint | Rechazo por ruta no permitida | `UnsafePathError` |
| Teacher sin API key | `ProductionTeacher` sin credencial | Error explícito, sin mock silencioso | `TeacherConfigurationError` |
| Timeout de teacher | API lenta | Reintentos limitados y error final | `TeacherUnavailableError` |
| OOM/CPU only | Hardware insuficiente | Plan CPU/grad accumulation o error claro | `ResourcePlanError` |
| Secuencia vacía | target vacío en evaluador | Se ignora muestra y se reporta `skipped` | Resultado con `num_skipped` |
| Estado inválido de experto | ACTIVE -> TRAINING directo | Transición rechazada | `InvalidTransitionError` |
| Fallo a mitad de cirugía | Excepción en capa k | Rollback estructural + state_dict | Resultado `rolled_back=True` |
| Pérdida NaN | Divergencia | Rollback transaccional | `status="rollback"` |
| Checkpoint corrupto | Safetensors inválido | Error controlado sin ejecutar pickle | `CheckpointIntegrityError` |
