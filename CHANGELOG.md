# Changelog

All notable changes to D-MoE are documented here. This project follows semantic versioning for the package; scientific validation status is tracked separately.

## [3.0.0] — 2026-11-30

### Added
- Strict Pydantic v2 configuration with schema v3 and v1/v2 migrations; unknown keys rejected.
- Independent validation datasets, leakage detection, `VERIFIED_HOLDOUT`/`UNVERIFIED_NO_HOLDOUT` statuses.
- Integrated continual learning: online EWC, stratified replay, KD/LwF, diagonal gradient projection, boundary/drift detectors.
- Expert Genome, safetensors artifact store with SHA-256, atomic registry with revisions, lineage DAG, lifecycle enforcement.
- Reversible evolution: bounded mutation, activation-clustering split with gain/retention gate, utility + quarantine pruning, meta-learning bandit.
- Functional consolidation: activation/behavior signatures, Fisher-weighted merge, validated rollback.
- Zero-downtime runtime: immutable versions, request leases, shadow mode, atomic promotion, draining, rollback, fingerprint checks.
- L1/L2/L3 expert memory manager with LRU/LFU/hybrid eviction and leased-expert protection.
- Truthful backend capability matrix and optional vLLM control-plane adapter (no simulated engine).
- Advanced routing strategies and multi-objective health monitor/fallback.
- Artifact manifests, optional Ed25519 signatures, model registry approvals/deployment history/rollback.
- Secret scanner and CycloneDX-style SBOM generator.
- Metrics, Prometheus exposition, structured redacted logs, tracing, snapshot and read-only dashboard with 10 panels.
- Real 2-process gloo smoke, verified sharded checkpoints, expert placement planner (`PLANNED_NOT_EXECUTED`).
- Eight proposal-only research agents, governance and labelled digital twin.
- Multi-seed protocol with reproducibility manifest, 95% CI and Markdown report.
- Runtime MoE capability discovery.
- Full SDD tree `specs/00`–`specs/10`, ADRs, requirements matrix and final 3.0 deliverables.

### Changed
- `AutonomousTrainer` no longer holds a global inference lock; training uses a dedicated cycle lock and legacy lock is API-compatible only.
- `AutonomousTrainer` never reuses training samples as validation.
- `SelfEvolvingMoESystem` now wires a `ContinualLearningEngine` and accepts optional holdout/task loaders.
- Package version is 3.0.0; `dmoe` CLI entry point added.

### Fixed
- Validation data leakage through buffer splitting.
- Silent config key dropping.
- Inference/evolution coupling.
- In-place mutation before promotion (fingerprint verifies candidates).
- Pruning without quarantine or archive.
- Pruning frequency-only risk (rare-domain protection + utility).

### Known limitations
See `KNOWN_LIMITATIONS.md`. No real-model, GPU, live vLLM, multi-node or production claim.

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
