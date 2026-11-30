# Benchmark Protocol — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `SYNTHETICALLY_VALIDATED`
- **Scope:** Multi-seed protocol, reproducibility manifest, aggregation, report.
- **Implementation:** `benchmarks/protocol.py`, `benchmarks/metrics.py`, `benchmarks/experiment_registry.py`, `experiments/protocol_demo.py`
- **Verification:** `pytest tests/scientific/test_protocol.py -q`; `python -m experiments.protocol_demo`
- **Limitations:** Synthetic model/data, 3 seeds, normal-approximation intervals, 8 test rows.

---

## 1. Protocol Contract

`ProtocolSpec` (Pydantic, `extra="forbid"`):

| Field | Meaning |
| :--- | :--- |
| `name` | Protocol id |
| `model_id` | e.g. `synthetic://MockMoEModel` |
| `model_mode` | `synthetic` or `real_model` |
| `model_checkpoint` | required for real mode |
| `dataset_ids`, `dataset_versions` | Data provenance |
| `variants` | Non-empty variant list |
| `seeds` | At least `min_seeds` |
| `metrics` | Reported metrics |
| `validation_status` | Claimed status |
| `limitations` | Explicit limitations |
| `min_seeds` | Minimum seed count |

## 2. Run

`MultiSeedProtocol.run(variant_fn, command, dataset_hashes)`:

1. For each variant × seed, call `variant_fn(variant, seed)`.
2. Require non-empty metrics.
3. Require `metrics_source == "measured"`.
4. Build `ExperimentRecord` with hardware, code version, datasets, limitations.
5. Append to `ExperimentRegistry`.
6. Aggregate mean/std/95% CI per variant/metric.
7. Emit Markdown.

**Rejection:** unmeasured metrics raise `ProtocolError`; real mode without checkpoint fails validation; too few seeds fail validation.

## 3. Reproducibility Manifest

`reproducibility_manifest()` records:

- UTC timestamp;
- git commit (`code_version()`);
- exact command;
- Python version;
- torch version;
- hardware snapshot;
- seeds;
- dataset hashes;
- environment allow-list;
- model id/mode/checkpoint.

## 4. Aggregation

`summarize(values)` returns mean, standard deviation, 95% interval and count. The interval uses a normal approximation (`1.96 * std / sqrt(n)`), not a t-distribution.

## 5. Measured Protocol Run

Source: `results/BENCHMARK_REPORT.md`.

- Protocol: `dmoE-3.0-synthetic-multiseed`
- Model: `synthetic://MockMoEModel`
- Seeds: 42, 43, 44
- Records: 9 (3 variants × 3 seeds)
- Validation: `SYNTHETICALLY_VALIDATED`
- Evaluation test split: 8 rows (limit 8)

| Variant | Experts | Loss | Retention | Gain |
| :--- | ---: | ---: | ---: | ---: |
| Static | 2 | 5.003791 ± 0.082341 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| Dynamic expert | 3 | 5.004219 ± 0.082951 | 99.983333 ± 0.028868 | −0.000428 ± 0.002734 |
| Full D-MoE | 6 | 5.004873 ± 0.083341 | 99.956667 ± 0.075056 | −0.001081 ± 0.006129 |

**Conclusion:** no measured specialization gain; do not claim improvement.

## 6. What a Real Benchmark Would Require

1. A licensed pre-trained MoE checkpoint.
2. A real held-out corpus with documented provenance.
3. Multiple seeds (≥ 5 recommended).
4. Equal compute/token budgets across variants.
5. Human or task-metric evaluation beyond loss.
6. Hardware and software pinning.
7. Independent reproduction.

## 7. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| Empty metrics | `ProtocolError` |
| `metrics_source != measured` | `ProtocolError` |
| Real mode without checkpoint | Validation error |
| Fewer than `min_seeds` | Validation error |
| Registry duplicate | Registry error |

## 8. Limitations

- Synthetic model and templated data.
- Three seeds; intervals indicative only.
- No t-distribution or bootstrap.
- No compute-budget normalization.
- No real-model or GPU run.
- Only 8 test rows per run.
- The protocol measures mechanics, not model quality.

## 9. Verification

```bash
pytest tests/scientific/test_protocol.py -q
python -m experiments.protocol_demo
```
