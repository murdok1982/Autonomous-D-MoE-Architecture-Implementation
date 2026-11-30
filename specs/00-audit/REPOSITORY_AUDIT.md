# REPOSITORY AUDIT — D-MoE 2.0

- **Date:** 2026-11-30
- **Repository:** `Autonomous-D-MoE-Architecture-Implementation`
- **Baseline commit:** `f2800fa` (`pequeñas modificaciones`)
- **Audit environment:** Linux x86_64, Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 5.24.1, 16 GB RAM, no CUDA.
- **Auditor:** Principal Orchestrator + `@architect` + `@redteam-auditor`

---

## 1. Executive Summary

The repository contained a functional synthetic prototype with real Hugging Face tensor-surgery primitives, but its scientific claims were not supported by its evidence. The most serious defects were:

1. A script named `experiment_real_moe.py` instantiated `Qwen2MoeForCausalLM` from a fresh config, i.e. **random weights**, and reported the result as a real-model experiment.
2. The ablation study hardcoded `spec_gain = 0.05` for the teacher-only variant and used a mock model; results were presented as architecture contributions.
3. `FINAL_VALIDATION_REPORT.md` declared the system `CERTIFIED & VALIDATED` despite synthetic data, five-item benchmarks and mock teachers.
4. CI referenced a non-existent `requirements.txt`, so the declared pipeline could not install dependencies.
5. Evaluation masked prompts via separate tokenization offsets, which is tokenizer-dependent and can silently train/evaluate on the wrong span.
6. Base-parameter integrity hashing cast tensors to float32 and relied on `requires_grad`, hiding fp16/bf16 changes and excluding partially trainable fused tensors.
7. Multi-layer surgery, buffer writes and router persistence were not atomic/round-trip safe.

After remediation all P0 items are fixed, 98 automated tests pass, lint/typing pass on the typed core, and the reports now declare only `SYNTHETICALLY_VALIDATED` for the executed experiments.

---

## 2. Inventory

| Area | Files | Assessment |
| :--- | :--- | :--- |
| Adapters / surgery | `adapters.py`, `tensor_surgeon.py` | Real fused/modular support; non-atomic multi-layer ops; duplicated `DynamicRouterGate`; lossy hash. |
| Training | `autonomous_trainer.py` | Transactional intent implemented; non-token-weighted validation; hooks not guaranteed; weight decay could drift shared tensors. |
| Evaluation | `benchmarks/evaluator.py` | Token misalignment; per-sample mean; hooks not in `finally`. |
| Data | `benchmarks/datasets.py`, `telemetry_and_buffer.py` | 5-item sets; no splits/versioning; buffer mutates inputs; record defaults invent quality/validation. |
| Teachers | `teacher_distiller.py` | Mock/production conflated; silent synthetic fallback on error. |
| Routing | `router_calibrator.py` | Useful confidence gate and metrics; no adaptive top-k or policy comparison. |
| Consolidation | `moe_consolidator.py` | Pruning based mainly on activation frequency; no validated merge rollback. |
| Experiments | `experiment_real_moe.py`, `ablation_study.py` | Random-weights “real” experiment; hardcoded ablation gain. |
| CI / packaging | `.github/workflows/ci.yml` | References missing `requirements.txt`; no pyproject. |
| Documentation | `README.md`, `FINAL_VALIDATION_REPORT.md`, `AUDIT.md` | Overclaims; no validation states; no real limitations matrix. |

---

## 3. Findings

### CRITICAL

| ID | Finding | Evidence | Resolution |
| :--- | :--- | :--- | :--- |
| C-01 | “Real MoE experiment” used randomly initialised `Qwen2MoeForCausalLM` with `MockTokenizer` and status `VALIDATED`. | `experiments/experiment_real_moe.py:47-57`, `results/real_moe_experiment.json` | `synthetic_mode`/`real_model_mode`, checkpoint requirement, weight fingerprint, provenance, validation states. |
| C-02 | Hardcoded `spec_gain = 0.05` in teacher-only ablation. | `experiments/ablation_study.py:73` | Rewritten to measured metrics; no hardcoded gain; regression test. |
| C-03 | False scientific certification in `FINAL_VALIDATION_REPORT.md`. | “CERTIFIED & VALIDATED” with 5 samples/mock teacher. | Rewritten report + `validation.py` evidence gate. |
| C-04 | CI cannot install dependencies (`requirements.txt` absent). | `.github/workflows/ci.yml:27` | `pyproject.toml`, `requirements.txt` wrapper, updated CI. |

### HIGH

| ID | Finding | Evidence | Resolution |
| :--- | :--- | :--- | :--- |
| H-01 | Prompt mask assumed `encode(prompt)` offsets match joint tokenization. | `benchmarks/evaluator.py:68-70` | Single-pass tokenization + offsets/suffix/prefix fallback (`tokenization.py`), token-weighted NLL/PPL. |
| H-02 | Integrity hash cast to float32 and relied on `requires_grad`. | `adapters.py:159-171` | Exact SHA-256 over name/shape/dtype/bytes with structural protected slices. |
| H-03 | Non-atomic `add/remove_expert_all_layers`. | `adapters.py:118-137` | Snapshot, postconditions, structural+tensor rollback, `SurgeryError`. |
| H-04 | `DynamicRouterGate` state_dict/load incompatible. | `adapters.py:61-67` | `_load_from_state_dict`, sidecar metadata, round-trip tests. |
| H-05 | Production teacher silently fell back to synthetic content. | `teacher_distiller.py:133-176` | Split interfaces; explicit errors; no synthetic fallback. |
| H-06 | `user_feedback=False` used as “no feedback” by callers. | experiments/benchmarks | Tri-state semantics; callers use `None`; tests for all three states. |
| H-07 | `ExperienceRecord` defaulted to quality 0.90 / validated True / synthetic teacher. | `telemetry_and_buffer.py:23-40` | v3 schema: `None`/`False`/explicit provenance; validated requires method+provenance. |
| H-08 | Buffer mutated caller dicts and wrote non-atomically. | `telemetry_and_buffer.py:150-178` | Copy inputs, content hash, RLock + flock, temp file + `os.replace`. |
| H-09 | Datasets too small and leak-prone; no splits/versioning. | `benchmarks/datasets.py` | Versioned registry, 70/15/15 splits, dedup/contamination checks, 500+ synthetic samples/domain. |
| H-10 | Hooks leaked on exceptions. | evaluator/trainer/orchestrator | `capture_router_outputs` context manager with `finally`. |

### MEDIUM

| ID | Finding | Resolution |
| :--- | :--- | :--- |
| M-01 | `DynamicRouterGate` duplicated in two modules. | Single implementation in `adapters.py`; `tensor_surgeon` re-exports. |
| M-02 | Pruning based almost exclusively on frequency. | Utility + frequency agreement; protected experts; measured validation gains. |
| M-03 | No EWC/replay/distillation implementation despite continual-learning claims. | Real `continual_learning` package with tests. |
| M-04 | No lifecycle states or recovery. | `lifecycle` state machine + safetensors expert checkpoints. |
| M-05 | No consolidation rollback. | `ConsolidationEngine.merge_with_validation`. |
| M-06 | No hardware-aware planning. | CPU/CUDA `ExecutionPlanner` with RAM/VRAM budgets. |
| M-07 | No capability declarations. | `model_integration/capabilities.py` with evidence paths. |
| M-08 | No experiment registry/immutable metrics. | `ExperimentRegistry` + `ExperimentRecord`. |
| M-09 | No security docs/tests. | `SECURITY.md`, threat model, test plan, security regression suite. |
| M-10 | `test_pipeline.py` used `Any` without importing it (worked only under PEP 649 lazy annotations). | Explicit typing imports. |

### LOW / INFORMATIONAL

| ID | Finding | Resolution |
| :--- | :--- | :--- |
| L-01 | Veneer Spanish/English mixed naming. | Documentation standardized: English technical, Spanish usage guide. |
| L-02 | `results/*.json` from previous run lacked provenance. | Regenerated with `metrics_source`, dataset hashes, validation status, limitations. |
| L-03 | No Parquet export. | Declared optional extra; JSONL is the supported default. |
| I-01 | No GPU available in audit environment. | CPU tests and CPU planning validated; GPU path is structured but not benchmarked. |

---

## 4. Verified Baseline vs Final

| Metric | Baseline | Final |
| :--- | :--- | :--- |
| Pytest tests | 17 (after fixing import bug) | 98 |
| Root pipeline | Pass | Pass |
| CI installability | Broken (`requirements.txt` missing) | `pip install -e ".[dev]"` |
| Lint | Not configured | `ruff check` passes |
| Typed core | Not configured | `mypy` passes on 25 scoped modules |
| Real-model experiment | Random weights labelled real | Requires verified checkpoint; synthetic labelled synthetic |
| Ablation | Hardcoded gain | Measured; negative gains reported honestly |
| Validation status | “CERTIFIED” | `SYNTHETICALLY_VALIDATED` evidence |
