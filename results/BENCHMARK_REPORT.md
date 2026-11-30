# Benchmark report: dmoE-3.0-synthetic-multiseed

- Model: `synthetic://MockMoEModel` (synthetic)
- Seeds: [42, 43, 44]
- Validation status: `SYNTHETICALLY_VALIDATED`
- Records: 9
- Code version: `1928991b560e695bab9645e61bee1fbc90328997`

## Aggregated metrics

| Variant | experts_count | loss_specialized_after | retention_pct | specialization_gain |
| :--- | ---: | ---: | ---: | ---: |
| 1_Baseline_Static | 2.000000 ± 0.000000 | 5.003791 ± 0.082341 | 100.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| 3_Baseline_Dynamic_Expert | 3.000000 ± 0.000000 | 5.004219 ± 0.082951 | 99.983333 ± 0.028868 | -0.000428 ± 0.002734 |
| 6_Full_D_MoE | 6.000000 ± 0.000000 | 5.004873 ± 0.083341 | 99.956667 ± 0.075056 | -0.001081 ± 0.006129 |

## Limitations

- Synthetic MockMoEModel and synthetic data; no real LLM was evaluated.
- Three seeds only; intervals are normal approximations.
- CPU-only execution.
- Synthetic evidence cannot be presented as a real-model improvement.
