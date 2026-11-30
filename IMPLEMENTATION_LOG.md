# IMPLEMENTATION LOG

## 2026-11-30 — D-MoE 2.0 audit and remediation

### Phase 0 — Audit
- Inspected all Python modules, tests, CI, results and reports.
- Installed reproducible Python 3.12 CPU environment.
- Baseline: test collection failed due to missing `Any` import under eager annotations.
- After minimal fix: 17 tests passed, root pipeline passed.
- Documented 4 CRITICAL, 10 HIGH, 10 MEDIUM, 3 LOW/INFO findings.

### Phase 1 — Packaging & CI
- Added `pyproject.toml` with core/dev/teacher/experiments/gpu extras.
- Added `requirements.txt` wrapper (`-e .`).
- Replaced CI to install package, ruff, mypy (typed core), pytest and root pipeline.
- Added ruff/mypy/pytest/coverage configuration.

### Phase 2 — P0 corrections
- `model_integration/loader.py`: synthetic/real modes, checkpoint verification, exact fingerprint, provenance.
- `teachers/*`: interface, mock, production (timeout/retry/rate limit/provenance), no silent fallback.
- `validation.py`: evidence-gated states.
- `experiments/ablation_study.py`: measured metrics, no hardcoded gain.
- `experiments/experiment_real_moe.py`: mode-aware, checkpoint-required real mode, validation report.
- `benchmarks/dataset_registry.py` + `datasets.py`: splits, dedup, contamination, versioning, 500+ synthetic samples/domain.
- `telemetry_and_buffer.py`: tri-state feedback, record v3, atomic buffer, single-pass dataset masking.
- `benchmarks/evaluator.py`: token-weighted NLL/PPL, skip diagnostics, hook context.
- `adapters.py`: atomic multi-layer surgery, router state-dict load, exact base integrity, sidecar metadata.
- `persistence/integrity.py`: exact byte-level fingerprints.
- `security/paths.py`: traversal/root checks, safe loaders, secret redaction.

### Phase 3 — New capabilities
- `neurogenesis/`: analyzer/hysteresis/factory/registry/initializer.
- `continual_learning/`: EWC, replay, distillation, forgetting, facade.
- `routing/`: adaptive top-k, calibration, policy comparison.
- `lifecycle/`: state machine, safetensors expert checkpoints, reversible retirement.
- `consolidation/`: redundancy detection, validated merge + rollback.
- `execution/`: CPU/CUDA resource planning.
- `model_integration/capabilities.py`: architecture capability registry.
- `benchmarks/experiment_registry.py` + `metrics.py`: immutable records and statistics.

### Phase 4 — Verification
- 98 tests passing.
- Root pipeline passing (6 scenarios).
- Synthetic Qwen experiment executed; recorded negative specialization gain honestly.
- Measured ablation executed; teacher-only gain exactly 0.
- Benchmark CLI executed; negative gain recorded.
- Ruff passes; mypy passes on 25 typed-core modules.
- pip-audit clean after setuptools upgrade.

### Problems encountered and fixes
1. `Any` missing in `test_pipeline.py` — added typing imports.
2. MockTokenizer lacked kwargs — tokenizer fallback handling + 2D tensor normalization.
3. Tokenizer fixture produced identical per-token NLL — fixture redesigned.
4. Qwen fused router is not `DynamicRouterGate` — round-trip test asserts native class + exact weights.
5. Replay returned zero samples for one new item — minimum one replay when history exists.
6. Ruff removed a re-exported `DynamicRouterGate` — explicit import + `__all__`.
7. Pruning test expectation changed — utility+frequency rule and new protection tests.
8. `pip-audit` initially flagged setuptools build-tool advisories — upgraded to 84.2.1.

### Decisions
- Native fused routers are preserved; modular routers use `DynamicRouterGate`.
- Shared fused tensors use masked gradients + zero weight decay + integrity gate.
- Pruning requires low frequency **and** low utility.
- Continual learning components are implemented/tested but not auto-wired into the default trainer (documented debt).
