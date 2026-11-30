# AUTONOMOUS EXECUTION BACKLOG

- **Project Name:** D-MoE 3.0 — Autonomous Dynamic Mixture of Experts
- **Current Phase:** `PHASE G — PRODUCTION HARDENING (docs/audit)`
- **Progress:** `28 / 28` D-MoE 2.0 tasks + `18 / 18` D-MoE 3.0 tasks verified (`100%`); final security sign-off pending
- **State Legend:**
  - `- [ ]` Pending (Listo para ejecutar)
  - `- [~]` In Progress (Asignado a subagente activo)
  - `- [x]` Verified Done (`@qa-verifier` aprobó build + tests + AC)
  - `- [!]` Blocked (Alcanzó 3/3 reintentos — requiere intervención de `@architect`)

---

## PHASE 0: AUDIT, PACKAGING & BASELINE

- [x] **TASK-001:** Auditar repositorio, dependencias, tests, CI y afirmaciones científicas.
  - **Owner:** `@architect` -> `@qa-verifier`
  - **Depends On:** `NONE`
  - **Spec Ref:** `specs/00-audit/*`
  - **Target Files:** `specs/00-audit/REPOSITORY_AUDIT.md`, `TECHNICAL_DEBT.md`, `RISK_REGISTER.md`, `DEPENDENCY_AUDIT.md`, `BASELINE_TEST_REPORT.md`
  - **Verification:** `pytest tests/ -q` baseline recorded; documents generated.
  - **Retries:** `0/3`

- [x] **TASK-002:** Crear packaging reproducible y CI real sin `requirements.txt` fantasma.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `ARCHITECTURE.md §1`
  - **Target Files:** `pyproject.toml`, `requirements.txt`, `.github/workflows/ci.yml`
  - **Verification:** `pip install -e ".[dev]"`, `ruff check ...`, CI workflow references only existing files.
  - **Retries:** `0/3`

- [x] **TASK-003:** Instanciar la máquina de estados `.factory/` desde plantillas maestras.
  - **Owner:** `@architect`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `~/.config/opencode/factory/templates/*`
  - **Target Files:** `.factory/SPEC.md`, `.factory/ARCHITECTURE.md`, `.factory/TASKS.md`, `.factory/SECURITY_AUDIT.md`
  - **Verification:** all template section headers preserved.
  - **Retries:** `0/3`

---

## PHASE 1: P0 CRITICAL CORRECTIONS

- [x] **TASK-004:** Separar `synthetic_mode` y `real_model_mode`, verificar checkpoints y registrar procedencia.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-002`
  - **Spec Ref:** `AC-01`, `AC-02`
  - **Target Files:** `dynamic_moe_system/model_integration/loader.py`, `experiments/experiment_real_moe.py`, `benchmarks/run.py`
  - **Verification:** `pytest tests/unit/test_model_loader.py -q`
  - **Retries:** `0/3`

- [x] **TASK-005:** Separar `TeacherInterface`, `MockTeacher` y `ProductionTeacher`; eliminar fallback silencioso.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-004`
  - **Spec Ref:** `AC-03`, `AC-04`
  - **Target Files:** `dynamic_moe_system/teachers/*`, `dynamic_moe_system/teacher_distiller.py`
  - **Verification:** `pytest tests/unit/test_teachers.py -q`
  - **Retries:** `0/3`

- [x] **TASK-006:** Reescribir ablación con métricas medidas y sin `spec_gain` hardcodeado.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-004`, `TASK-005`
  - **Spec Ref:** `AC-05`
  - **Target Files:** `experiments/ablation_study.py`, `benchmarks/metrics.py`
  - **Verification:** `pytest tests/scientific/test_ablation_measured.py -q`
  - **Retries:** `0/3`

- [x] **TASK-007:** Introducir estados de validación científica y prohibir claims sin evidencia.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `AC-06`
  - **Target Files:** `dynamic_moe_system/validation.py`, `FINAL_VALIDATION_REPORT.md`
  - **Verification:** `pytest tests/unit/test_validation_status.py -q`
  - **Retries:** `0/3`

- [x] **TASK-008:** Versionar datasets con splits disjuntos, deduplicación y control de contaminación.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `AC-07`
  - **Target Files:** `benchmarks/dataset_registry.py`, `benchmarks/datasets.py`
  - **Verification:** `pytest tests/unit/test_datasets.py -q`
  - **Retries:** `0/3`

- [x] **TASK-009:** Corregir semántica tri-estado de `user_feedback` y todos sus llamadores.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `AC-08`
  - **Target Files:** `dynamic_moe_system/telemetry_and_buffer.py`, `dynamic_moe_system/orchestrator.py`, experiments/benchmarks
  - **Verification:** `pytest tests/unit/test_feedback_semantics.py -q`
  - **Retries:** `0/3`

- [x] **TASK-010:** Eliminar defaults de calidad/validación en `ExperienceRecord`; procedencia obligatoria.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-009`
  - **Spec Ref:** `AC-09`
  - **Target Files:** `dynamic_moe_system/telemetry_and_buffer.py`
  - **Verification:** `pytest tests/unit/test_experience_record.py -q`
  - **Retries:** `0/3`

- [x] **TASK-011:** Corregir alineación de tokens, loss/PPL ponderadas y limpieza de hooks.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-001`
  - **Spec Ref:** `AC-10`, `AC-11`
  - **Target Files:** `dynamic_moe_system/tokenization.py`, `dynamic_moe_system/hooks.py`, `benchmarks/evaluator.py`, `dynamic_moe_system/autonomous_trainer.py`
  - **Verification:** `pytest tests/unit/test_evaluator_loss.py -q`
  - **Retries:** `0/3`

- [x] **TASK-012:** Implementar round-trip de routers dinámicos y persistencia de checkpoints.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-004`
  - **Spec Ref:** `AC-12`
  - **Target Files:** `dynamic_moe_system/adapters.py`
  - **Verification:** `pytest tests/integration/test_router_roundtrip.py -q`
  - **Retries:** `0/3`

- [x] **TASK-013:** Hacer atómicas las operaciones add/remove en todas las capas con rollback.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-012`
  - **Spec Ref:** `AC-13`
  - **Target Files:** `dynamic_moe_system/adapters.py`
  - **Verification:** `pytest tests/unit/test_atomic_surgery.py -q`
  - **Retries:** `0/3`

- [x] **TASK-014:** Sustituir fingerprint lossy por hash exacto (nombre, shape, dtype, bytes).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-012`
  - **Spec Ref:** `AC-14`
  - **Target Files:** `dynamic_moe_system/persistence/integrity.py`, `dynamic_moe_system/adapters.py`
  - **Verification:** `pytest tests/unit/test_integrity.py -q`
  - **Retries:** `0/3`

- [x] **TASK-015:** Endurecer `ExperienceBuffer`: sin mutación, dedup, lock, escritura atómica.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-010`
  - **Spec Ref:** `AC-15`
  - **Target Files:** `dynamic_moe_system/telemetry_and_buffer.py`
  - **Verification:** `pytest tests/unit/test_buffer_hardening.py -q`
  - **Retries:** `0/3`

---

## PHASE 2: NEW ENGINEERING CAPABILITIES

- [x] **TASK-016:** Implementar neurogénesis con histéresis, evidencia mínima y límites.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-004`
  - **Spec Ref:** `AC-16`
  - **Target Files:** `dynamic_moe_system/neurogenesis/__init__.py`
  - **Verification:** `pytest tests/unit/test_neurogenesis.py -q`
  - **Retries:** `0/3`

- [x] **TASK-017:** Implementar EWC, replay, distillation y forgetting metrics.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-011`
  - **Spec Ref:** `AC-17`, `AC-18`, `AC-19`
  - **Target Files:** `dynamic_moe_system/continual_learning/*`
  - **Verification:** `pytest tests/unit/test_continual_learning.py -q`
  - **Retries:** `0/3`

- [x] **TASK-018:** Implementar routing adaptativo con top-k dinámico, calibración y comparación.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-011`
  - **Spec Ref:** `AC-20`
  - **Target Files:** `dynamic_moe_system/routing/__init__.py`, `dynamic_moe_system/orchestrator.py`
  - **Verification:** `pytest tests/unit/test_adaptive_routing.py -q`
  - **Retries:** `0/3`

- [x] **TASK-019:** Implementar lifecycle de expertos con estados y recuperación desde checkpoint.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-012`
  - **Spec Ref:** `AC-21`
  - **Target Files:** `dynamic_moe_system/lifecycle/__init__.py`
  - **Verification:** `pytest tests/unit/test_lifecycle.py -q`
  - **Retries:** `0/3`

- [x] **TASK-020:** Implementar consolidación validada con detección de redundancia y rollback.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-013`
  - **Spec Ref:** `AC-22`
  - **Target Files:** `dynamic_moe_system/consolidation/__init__.py`, `dynamic_moe_system/moe_consolidator.py`
  - **Verification:** `pytest tests/unit/test_consolidation_safety.py tests/test_consolidator_utility.py -q`
  - **Retries:** `0/3`

- [x] **TASK-021:** Implementar planificador de ejecución CPU/CUDA sin asumir GPU.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-002`
  - **Spec Ref:** `AC-23`
  - **Target Files:** `dynamic_moe_system/execution/__init__.py`
  - **Verification:** `pytest tests/unit/test_execution_planner.py -q`
  - **Retries:** `0/3`

- [x] **TASK-022:** Declarar capacidades de adaptadores respaldadas por tests.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-012`
  - **Spec Ref:** `AC-24`
  - **Target Files:** `dynamic_moe_system/model_integration/capabilities.py`, `tests/integration/test_adapter_capabilities.py`
  - **Verification:** `pytest tests/integration/test_adapter_capabilities.py -q`
  - **Retries:** `0/3`

- [x] **TASK-023:** Implementar registro de experimentos y métricas con seeds/IC.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-006`
  - **Spec Ref:** `AC-25`
  - **Target Files:** `benchmarks/experiment_registry.py`, `benchmarks/metrics.py`
  - **Verification:** `pytest tests/scientific/test_experiment_registry.py -q`
  - **Retries:** `0/3`

---

## PHASE 3: SECURITY, QA & RELEASE

- [x] **TASK-024:** Endurecer rutas, deserialización y redacción de secretos.
  - **Owner:** `@redteam-auditor` -> `@builder`
  - **Depends On:** `TASK-012`
  - **Spec Ref:** `AC-26`
  - **Target Files:** `dynamic_moe_system/security/*`, `SECURITY.md`, `specs/security/*`
  - **Verification:** `pytest tests/security/test_checkpoint_security.py -q`
  - **Retries:** `0/3`

- [x] **TASK-025:** Ejecutar suite completa, pipeline raíz y experimentos medidos.
  - **Owner:** `@qa-verifier`
  - **Depends On:** `TASK-016..TASK-024`
  - **Spec Ref:** `SPEC.md §3`
  - **Target Files:** `tests/**`, `results/*`
  - **Verification:** `pytest tests/ -q`, `python test_pipeline.py`, `python -m experiments.ablation_study --seeds 1 --limit 4`
  - **Retries:** `0/3`

- [x] **TASK-026:** Auditar seguridad final y cerrar hallazgos CRITICAL/HIGH.
  - **Owner:** `@redteam-auditor`
  - **Depends On:** `TASK-024`
  - **Spec Ref:** `SECURITY_AUDIT.md §1-5`
  - **Target Files:** `.factory/SECURITY_AUDIT.md`, `SECURITY.md`
  - **Verification:** `0 CRITICAL and 0 HIGH findings`
  - **Retries:** `0/3`

- [x] **TASK-027:** Revisar documentación, diagramas Mermaid, README y guía en español.
  - **Owner:** `@builder` -> `@ui-artisan`
  - **Depends On:** `TASK-025`
  - **Spec Ref:** `SPEC.md §4`
  - **Target Files:** `README.md`, `docs/*`
  - **Verification:** Mermaid blocks present; implemented/experimental/planned clearly separated.
  - **Retries:** `0/3`

- [x] **TASK-028:** Generar informe final honesto con matriz de estado y limitaciones.
  - **Owner:** `@architect` -> `@qa-verifier`
  - **Depends On:** `TASK-025..TASK-027`
  - **Spec Ref:** `SPEC.md §3`
  - **Target Files:** `FINAL_DMOE_2.0_REPORT.md`, `FACTORY_STATUS.md`, `IMPLEMENTATION_LOG.md`, `KNOWN_ISSUES.md`, `CHANGELOG.md`
  - **Verification:** every matrix row has evidence + limitations; no unverified claim.
  - **Retries:** `0/3`

---

## PHASE 4: D-MOÉ 3.0 — EVOLUTION, RUNTIME, SCIENCE & HARDENING

- [x] **TASK-029:** Configuración Pydantic v2 estricta, versionada y migrable.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-003`
  - **Spec Ref:** `AC-28`
  - **Target Files:** `dynamic_moe_system/config.py`, `tests/unit/test_config_strict.py`
  - **Verification:** `pytest tests/unit/test_config_strict.py -q`
  - **Retries:** `0/3`

- [x] **TASK-030:** Integrar validación independiente, anti-leakage y CL en el trainer.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-017`
  - **Spec Ref:** `AC-29`, `AC-33`
  - **Target Files:** `autonomous_trainer.py`, `continual_learning/engine.py`, `tests/integration/test_continual_trainer.py`
  - **Verification:** `pytest tests/integration/test_continual_trainer.py -q`
  - **Retries:** `0/3`

- [x] **TASK-031:** Expert Genome, artefactos, linaje, registro y ciclo de vida.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-030`
  - **Spec Ref:** `AC-30`
  - **Target Files:** `dynamic_moe_system/expert_genome/*`
  - **Verification:** `pytest tests/unit/test_expert_genome.py -q`
  - **Retries:** `0/3`

- [x] **TASK-032:** Evolución reversible: mutación, split, poda con cuarentena y meta-learning.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-031`
  - **Spec Ref:** `AC-31`
  - **Target Files:** `dynamic_moe_system/evolution/*`
  - **Verification:** `pytest tests/unit/test_evolution_operations.py -q`
  - **Retries:** `0/3`

- [x] **TASK-033:** Consolidación funcional/Fisher validada.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-031`
  - **Spec Ref:** `AC-32`
  - **Target Files:** `dynamic_moe_system/consolidation/strategies.py`
  - **Verification:** `pytest tests/unit/test_consolidation_strategies.py -q`
  - **Retries:** `0/3`

- [x] **TASK-034:** Routing avanzado multiobjetivo y monitor de salud.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-018`
  - **Spec Ref:** `AC-34`
  - **Target Files:** `dynamic_moe_system/routing/strategies.py`
  - **Verification:** `pytest tests/unit/test_routing_strategies.py -q`
  - **Retries:** `0/3`

- [x] **TASK-035:** Runtime zero-downtime con leases, shadow, promoción atómica y rollback.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-030`
  - **Spec Ref:** `AC-35`
  - **Target Files:** `dynamic_moe_system/runtime/*`
  - **Verification:** `pytest tests/integration/test_zero_downtime_runtime.py -q`
  - **Retries:** `0/3`

- [x] **TASK-036:** Gestor de memoria L1/L2/L3 con eviction segura.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-035`
  - **Spec Ref:** `AC-36`
  - **Target Files:** `dynamic_moe_system/runtime/memory.py`
  - **Verification:** `pytest tests/unit/test_memory_manager.py -q`
  - **Retries:** `0/3`

- [x] **TASK-037:** Matriz de capacidades de backends y adaptador vLLM opcional.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-035`
  - **Spec Ref:** `AC-37`
  - **Target Files:** `runtime/backends.py`, `runtime/vllm_adapter.py`
  - **Verification:** `pytest tests/unit/test_backends_security.py -q`
  - **Retries:** `0/3`

- [x] **TASK-038:** Manifiestos, firmas Ed25519 opcionales, registro de modelos.
  - **Owner:** `@redteam-auditor` -> `@builder`
  - **Depends On:** `TASK-024`
  - **Spec Ref:** `AC-38`
  - **Target Files:** `security/provenance.py`, `security/model_registry.py`
  - **Verification:** `pytest tests/security/test_provenance_registry.py -q`
  - **Retries:** `0/3`

- [x] **TASK-039:** Observabilidad (métricas, logs, trazas, snapshot) y dashboard read-only.
  - **Owner:** `@builder` -> `@ui-artisan` -> `@qa-verifier`
  - **Depends On:** `TASK-035`
  - **Spec Ref:** `AC-39`
  - **Target Files:** `observability/*`, `dashboard/*`
  - **Verification:** `pytest tests/unit/test_observability_dashboard.py -q`
  - **Retries:** `0/3`

- [x] **TASK-040:** Prerrequisitos distribuidos reales (gloo, shards, placement).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-035`
  - **Spec Ref:** `AC-40`
  - **Target Files:** `distributed/*`
  - **Verification:** `pytest tests/integration/test_distributed_prereqs.py -q`
  - **Retries:** `0/3`

- [x] **TASK-041:** Agentes de investigación, gobernanza y digital twin etiquetado.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-031`
  - **Spec Ref:** `AC-41`
  - **Target Files:** `intelligence/*`
  - **Verification:** `pytest tests/unit/test_intelligence.py -q`
  - **Retries:** `0/3`

- [x] **TASK-042:** Protocolo multiseed con manifiesto de reproducibilidad e informe.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-023`
  - **Spec Ref:** `AC-42`
  - **Target Files:** `benchmarks/protocol.py`, `experiments/protocol_demo.py`
  - **Verification:** `pytest tests/scientific/test_protocol.py -q`
  - **Retries:** `0/3`

- [x] **TASK-043:** Descubrimiento de capacidades de modelos reales.
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-022`
  - **Spec Ref:** `AC-43`
  - **Target Files:** `model_integration/discovery.py`
  - **Verification:** `pytest tests/unit/test_model_discovery.py -q`
  - **Retries:** `0/3`

- [x] **TASK-044:** Demostración medida de zero-downtime (142 peticiones durante entrenamiento).
  - **Owner:** `@builder` -> `@qa-verifier`
  - **Depends On:** `TASK-035`
  - **Spec Ref:** `AC-35`
  - **Target Files:** `experiments/zero_downtime_demo.py`, `results/zero_downtime_demo.json`
  - **Verification:** `python -m experiments.zero_downtime_demo`
  - **Retries:** `0/3`

- [x] **TASK-045:** Ejecutar suite completa D-MoE 3.0 (169 tests) y gates.
  - **Owner:** `@qa-verifier`
  - **Depends On:** `TASK-029..TASK-044`
  - **Spec Ref:** `SPEC.md §3`
  - **Target Files:** `tests/**`, `results/*`
  - **Verification:** `pytest tests/ -q`, `ruff`, `mypy`, `scripts/verify.sh`
  - **Retries:** `0/3`

- [x] **TASK-046:** Documentación SDD, informes finales y roadmap.
  - **Owner:** `@architect` -> `@builder`
  - **Depends On:** `TASK-045`
  - **Spec Ref:** `SPEC.md §4`
  - **Target Files:** `specs/**`, `README.md`, `FINAL_DMOE_3.0_REPORT.md`, etc.
  - **Verification:** docs reviewed against code; no unverified claim.
  - **Retries:** `0/3`

---

## DYNAMIC SECURITY & QA REMEDIATION QUEUE

| ID | Severity | Scope | Status | Evidence |
| :--- | :--- | :--- | :--- | :--- |
| SEC-FIX-001 | HIGH | Unsigned manifest/promotion authenticity | REMEDIATED | `verify_manifest` integrity vs authentic; registry strict default; `test_unsigned_manifest_is_not_promotable_by_default` |
| SEC-FIX-002 | HIGH | Rollback re-activated rejected model | REMEDIATED | recorded previous_version + approval/manifest re-check; `test_rollback_cannot_reactivate_rejected_version` |
| SEC-FIX-003 | MEDIUM | SecurityConfig/loader path confinement | PARTIAL | real mode fail-closed without roots; manifest wiring remains |
| SEC-FIX-004 | MEDIUM | Retired version new leases | REMEDIATED | `acquire` rejects ARCHIVED/ROLLED_BACK |
| SEC-FIX-005 | MEDIUM | Audit tail truncation | REMEDIATED (local anchor) | anchor + optional HMAC; truncation test |
| SEC-FIX-006 | MEDIUM | Secret scanner bypass | REMEDIATED (tests/audit allowlist retained) | `.js/.html/.ts` + 10MB |
| SEC-FIX-007 | MEDIUM | Unbounded stores | REMEDIATED | caps on events/histograms/log/proposals |
| SEC-FIX-008 | MEDIUM | Dashboard remote bind | REMEDIATED | non-loopback requires explicit opt-in; realpath |
| SEC-FIX-009 | MEDIUM | Governance override | REMEDIATED | signature/human-override defaults hardened |
| SEC-FIX-010 | LOW batch | Misc hardening | PARTIAL | redaction/Prometheus/teacher lock/registry JSON/experiment lock fixed; action SHA pinning/accepted items remain |

Final gate: **PASS — 0 CRITICAL / 0 HIGH open**. Remaining MEDIUM/LOW are non-blocking hardening items listed in `SECURITY_AUDIT.md`.

---

## CIRCUIT BREAKER & FAILURE ESCALATION LOG

| Task ID | Attempt | Failure Symptom / Stack Trace Summary | Root Cause & Architectural Fix (`@architect`) |
| :--- | :--- | :--- | :--- |
| TASK-011 | 1/3 | Evaluator test: simple mean vs token-weighted loss indistinguishable with uniform NLL fixture | Test fixture produced identical per-token NLL; fixed fixture to distinguish labels, implementation unchanged. |
| TASK-012 | 1/3 | Qwen fused router is `Qwen2MoeTopKRouter`, not `DynamicRouterGate` | Fused architectures preserve native router; round-trip test asserts class + exact weights. DynamicRouterGate remains the modular implementation. |
| TASK-015 | 1/3 | Replay batch had zero samples for a single new item (`int(1*0.3)=0`) | Engine now guarantees one replay sample when history exists. |
