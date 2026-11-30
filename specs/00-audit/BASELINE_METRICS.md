# Baseline Metrics — D-MoE 3.0

- **Status:** `MEASURED` (`SYNTHETICALLY_VALIDATED` for model-quality metrics)
- **Date:** 2026-11-30
- **Environment:** CPU only, Python 3.12.16, torch 2.15.0+cpu, transformers 5.24.1, pydantic 2.14.4.
- **Scope:** Record only values actually measured in this workspace. No extrapolation.
- **Sources:** `pytest tests/ -q`, `results/zero_downtime_demo.json`, `results/protocol_demo.json`, `results/BENCHMARK_REPORT.md`.
- **Implementation:** Measurement originates from `tests/`, `experiments/zero_downtime_demo.py`, `experiments/protocol_demo.py`, `dynamic_moe_system/distributed/smoke.py`.
- **Verification:** Re-run the commands in Section 6 and compare; do not copy values without a fresh run.

---

## 1. Test Suite

| Metric | Value | Command |
| :--- | ---: | :--- |
| Tests passed | 169 | `pytest tests/ -q` |
| Tests failed | 0 | `pytest tests/ -q` |
| Tests skipped | 2 | CUDA device required (`tests/gpu/test_cuda_contract.py`) |
| Runtime | 15.11 s | `pytest tests/ -q` |
| Python | 3.12.16 | `python -V` |
| PyTorch | 2.15.0+cpu | `python -c "import torch; print(torch.__version__)"` |
| Transformers | 5.24.1 | `python -c "import transformers; print(transformers.__version__)"` |
| Pydantic | 2.14.4 | `python -c "import pydantic; print(pydantic.VERSION)"` |

The 169/0 figure is the measured suite in the reference environment. It includes unit, integration, scientific, security and legacy regression tests.

## 2. Zero-Downtime Demo

Source: `results/zero_downtime_demo.json`. Model: `synthetic://MockMoEModel`.

| Metric | Measured value |
| :--- | ---: |
| Baseline loss | 4.990909 |
| Candidate loss before training | 4.990909 |
| Candidate loss after training | 1.790374 |
| Requests served during training | >100 (157 in recorded run; timing-dependent) |
| Active fingerprint unchanged during training | true |
| Promotion decision | `PASS` |
| Rollback | `OK` |
| Validation status | `SYNTHETICALLY_VALIDATED` |

**Interpretation:** over 100 inference requests completed while a candidate trained. The active model fingerprint did not change, and promotion plus rollback both succeeded. This validates process-local lease/swap mechanics on a mock model. It does **not** validate serving quality, real-model behavior, GPU memory safety, or external traffic.

## 3. Multi-Seed Protocol (Synthetic)

Source: `results/BENCHMARK_REPORT.md`; protocol `dmoE-3.0-synthetic-multiseed`; seeds 42, 43, 44; 9 records (3 variants × 3 seeds); each evaluation uses 8 test rows (limit 8).

| Variant | Experts | Loss after specialization | Retention (%) | Specialization gain |
| :--- | ---: | ---: | ---: | ---: |
| `1_Baseline_Static` | 2 | 5.003791 ± 0.082341 | 100.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| `3_Baseline_Dynamic_Expert` | 3 | 5.004219 ± 0.082951 | 99.983333 ± 0.028868 | −0.000428 ± 0.002734 |
| `6_Full_D_MoE` | 6 | 5.004873 ± 0.083341 | 99.956667 ± 0.075056 | −0.001081 ± 0.006129 |

Uncertainties are 95% intervals computed with a normal approximation over three seeds.

**Conclusion:** On this tiny synthetic task, the full system shows **no specialization gain**; the point estimate is slightly negative and the interval overlaps zero. D-MoE 3.0 therefore does not claim an improvement over the static baseline.

## 4. Distributed Smoke

| Metric | Value |
| :--- | :--- |
| Backend | gloo |
| Processes | 2 |
| Operation | `all_reduce` sum |
| Reduced value | 3.0 |
| Expected | 3.0 |
| `ok` | true |

This proves that two local processes can initialize a gloo group and agree on a reduction. It does **not** prove NCCL, multi-node, fault tolerance or expert-parallel execution.

## 5. What Is Not Measured

| Item | Status |
| :--- | :--- |
| Real pre-trained MoE loss/perplexity | not measured |
| GPU throughput or VRAM usage | not measured (no CUDA) |
| Live vLLM latency/throughput | not measured (not installed) |
| Multi-node scaling | not measured |
| Human/linguistic quality | not measured |
| Production incident behavior | not measured |

## 6. Reproduction Commands

```bash
pytest tests/ -q
python -m experiments.zero_downtime_demo
python -m experiments.protocol_demo
python -m dynamic_moe_system.distributed.smoke --world-size 2
```

## 7. Limitations

- Timings are environment-specific and not benchmark-grade.
- The synthetic protocol uses templated data and a mock MoE; results are not evidence of real LLM quality.
- Normal-approximation intervals with three seeds are indicative only.
- Any future number must be regenerated, not copied from this document.
