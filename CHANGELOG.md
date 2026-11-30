# Changelog

All notable changes to D-MoE are documented here. This project follows semantic versioning for the package; scientific validation status is tracked separately.

## [2.0.0] — 2026-11-30

### Added
- Explicit `synthetic_mode` and `real_model_mode` with checkpoint verification and provenance.
- `TeacherInterface`, `MockTeacher`, `ProductionTeacher` with retries, timeout, rate limiting and provenance.
- Evidence-gated validation states (`NOT_TESTED` … `PRODUCTION_READY`).
- Versioned datasets with train/validation/test splits, dedup and contamination checks.
- Transactional `ExperienceBuffer` v3 and evidence-based `ExperienceRecord`.
- Single-pass tokenization, token-weighted loss/perplexity and hook context manager.
- Atomic multi-layer expert surgery with full rollback.
- Exact byte-level base-parameter fingerprints.
- `DynamicRouterGate` state-dict round-trip and adapter sidecar metadata.
- Neurogenesis analyzer/factory/registry with hysteresis and capacity.
- EWC, replay buffer, distillation loss and forgetting metrics.
- Adaptive routing with dynamic top-k, calibration and policy comparison.
- Expert lifecycle state machine with reversible retirement.
- Consolidation redundancy detection and validated merge rollback.
- Hardware-aware execution planner with functional CPU path.
- Architecture capability registry.
- Immutable experiment registry and statistical metric helpers.
- Security path validation, safe deserialization and secret redaction.
- CI, `pyproject.toml`, ruff, mypy, pytest configuration.
- SECURITY.md, threat model, security test plan, full specs and final report.

### Changed
- Ablation study now measures every variant; hardcoded `spec_gain` removed.
- Experiment reports now state model/dataset/hardware/seed/status/limitations.
- `FINAL_VALIDATION_REPORT.md` corrected from “CERTIFIED” to `SYNTHETICALLY_VALIDATED`.
- Pruning now requires low frequency **and** low multi-factor utility.
- `user_feedback` callers now use `None` for “no feedback”.
- `ExperienceRecord.validated` defaults to `False`; quality/teacher/provenance are explicit.
- Trainer validation loss is token-weighted; shared tensors receive zero weight decay.

### Fixed
- Missing `Any` import that broke eager-annotation Python versions.
- Prompt-mask misalignment in evaluation.
- Per-sample mean loss and incorrect perplexity derivation.
- Hooks leaked on exceptions.
- Base hash float32 casting and `requires_grad` dependence.
- Partial multi-layer structural modifications.
- Buffer input mutation, race conditions and non-atomic writes.
- CI reference to a non-existent `requirements.txt`.
- Silent mock teacher fallback in production mode.
- Ablation hardcoded gain and mock-only claims.

### Deprecated
- `FrontierTeacherClient` remains as a compatibility facade; new code should use `MockTeacher`/`ProductionTeacher`.
- `DynamicMoESurgeon` remains as a facade over adapters.

### Known limitations
See `KNOWN_ISSUES.md`. This release does **not** claim production or real-model validation.
