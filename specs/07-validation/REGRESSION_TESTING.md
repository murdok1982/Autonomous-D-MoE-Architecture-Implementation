# Regression Testing — D-MoE 3.0

- **Status:** `VERIFIED` (169 passed, 2 skipped)
- **Scope:** Test taxonomy, critical regressions, commands, gaps.
- **Implementation:** `tests/unit`, `tests/integration`, `tests/scientific`, `tests/security`, legacy `tests/test_*.py`
- **Verification:** `pytest tests/ -q`
- **Limitations:** Two GPU tests skipped; no fault-injection or long-running soak tests.

---

## 1. Suite Composition

| Suite | Purpose | Examples |
| :--- | :--- | :--- |
| `tests/unit` | Component contracts | config, genome, evolution, memory, routing, consolidation, observability |
| `tests/integration` | Cross-module behavior | zero-downtime runtime, continual trainer, distributed, adapter capabilities |
| `tests/scientific` | Protocol/reproducibility | multi-seed, ablation measured, experiment registry |
| `tests/security` | Boundary controls | path traversal, safe load, manifests, registry |
| Legacy `tests/test_*.py` | Historical invariants | tensor surgery, buffer, router calibration, teacher quality |
| `tests/gpu` | CUDA contracts | skipped when no CUDA |

## 2. Measured Result

```text
169 passed, 2 skipped in 15.11s
```

Skipped:
- `tests/gpu/test_cuda_contract.py::test_cuda_environment_is_reported_truthfully`
- `tests/gpu/test_cuda_contract.py::test_inference_plane_leases_on_cuda`

## 3. Regression Invariants

| Invariant | Test |
| :--- | :--- |
| Unknown config keys rejected | `test_config_strict.py` |
| Base weights do not drift | `test_trainer_rollback.py`, integrity tests |
| Multi-layer surgery is atomic | `test_atomic_surgery.py` |
| Mutation is exactly reversible | `test_evolution_operations.py` |
| Split rolls back on failure | `test_evolution_operations.py` |
| Prune requires quarantine | `test_evolution_operations.py` |
| Leased version not archived | `test_zero_downtime_runtime.py` |
| Fingerprint blocks in-place mutation | `test_zero_downtime_runtime.py` |
| Validation never reuses training rows | `test_continual_trainer.py` |
| Unsafe checkpoint paths rejected | `test_checkpoint_security.py` |
| Manifest tampering detected | `test_provenance_registry.py` |
| vLLM never faked | `test_backends_security.py` |
| Dashboard read-only + headers | `test_observability_dashboard.py` |
| Shard corruption detected | `test_distributed_prereqs.py` |

## 4. Test Gaps

| Gap | Risk |
| :--- | :--- |
| No `EventBus` test | Hash chain regressions undetected |
| No GPU execution | CUDA path untested |
| No live vLLM | Adapter behavior with real engine unverified |
| No multi-node | Distributed claims limited |
| No fault injection | Crash consistency unproven |
| No load/soak test | Memory/leaks unknown |
| No fuzzing | Parser edge cases unknown |
| No real-model test | Quality claims blocked |
| No human evaluation | Linguistic quality unknown |

## 5. CI

`.github/workflows/ci.yml` installs the package and runs lint/tests on CPU. It does not run GPU, vLLM, multi-node or real-model jobs.

## 6. Running Subsets

```bash
pytest tests/unit -q
pytest tests/integration -q
pytest tests/scientific -q
pytest tests/security -q
pytest tests/ -q
```

## 7. Regression Policy

1. Every fixed bug gets a regression test.
2. No test may skip silently; skips require a reason.
3. A test that does not assert the essential operation does not count.
4. New features require at least one negative-path test.
5. Security fixes require a security regression test.
6. Synthetic results must assert the validation status cap.

## 8. Limitations

- Test count is a point-in-time measurement.
- Passing tests do not prove production safety.
- Coverage is not reported here.
- The suite runs on CPU only.
- Some legacy tests assert historical behavior rather than D-MoE 3.0 contracts.

## 9. Verification

```bash
pytest tests/ -q
```
