# PROJECT SPECIFICATION (SINGLE SOURCE OF TRUTH)

- **Project Name:** D-MoE 2.0 — Dynamic Modular Mixture of Experts
- **Status:** `IN_PROGRESS`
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

## 4. UI/UX & AESTHETIC CONTRACT (`@ui-artisan` Gate)

Este proyecto es una librería/CLI científica, no una aplicación web. El contrato visual aplica a:

- **Visual Direction:** Informes Markdown técnicos, tablas claras, diagramas Mermaid, sin decoración engañosa.
- **Design Tokens:** N/A (sin frontend).
- **Mandatory UI States:** N/A.
- **Responsiveness & Accessibility:** Documentación legible en GitHub; diagramas con texto alternativo.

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
