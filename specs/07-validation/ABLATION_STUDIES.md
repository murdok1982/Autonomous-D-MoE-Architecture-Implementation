# Ablation Studies — D-MoE 3.0

- **Status:** `PARTIAL` (`SYNTHETICALLY_VALIDATED` for the 3-variant protocol)
- **Scope:** What was ablated, what was not, and how to read the result.
- **Implementation:** `experiments/protocol_demo.py` (3 variants), `experiments/ablation_study.py` (legacy measured runner)
- **Verification:** `python -m experiments.protocol_demo`; `pytest tests/scientific/test_ablation_measured.py -q`
- **Limitations:** No full factorial ablation; no real model; no GPU; no human evaluation.

---

## 1. Ablation Design

The D-MoE 3.0 protocol compares three cumulative variants:

| Variant | Experts | What it isolates |
| :--- | ---: | :--- |
| `1_Baseline_Static` | 2 | Static MoE baseline |
| `3_Baseline_Dynamic_Expert` | 3 | Dynamic expert addition |
| `6_Full_D_MoE` | 6 | Full stack (`SYNTHETICALLY_VALIDATED`) |

This is a **cumulative** comparison, not a factorial ablation. It cannot attribute an effect to a single technique.

## 2. Measured Result

From `results/BENCHMARK_REPORT.md` (seeds 42, 43, 44):

| Variant | Loss | Retention | Specialization gain |
| :--- | ---: | ---: | ---: |
| Static | 5.003791 ± 0.082341 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| Dynamic expert | 5.004219 ± 0.082951 | 99.983333 ± 0.028868 | −0.000428 ± 0.002734 |
| Full D-MoE | 5.004873 ± 0.083341 | 99.956667 ± 0.075056 | −0.001081 ± 0.006129 |

**Finding:** no positive specialization gain. The full system is slightly worse in point estimate, within noise. This is a negative result and is reported as such.

## 3. What This Does and Does Not Show

**Does show:**
- The variants run end-to-end under the same protocol.
- Metrics are recorded with seeds, hardware and dataset versions.
- The full stack does not collapse or catastrophically forget on this task.
- Retention remains near 100% on the tiny synthetic evaluation.

**Does not show:**
- That any component improves quality.
- That EWC/replay/KD contribute individually.
- That the result generalizes to real models or longer tasks.
- That more experts are better.
- That the architecture is superior to a static baseline.

## 4. Missing Ablations

| Ablation | Status |
| :--- | :--- |
| EWC on/off | not run in the 3.0 protocol |
| Replay on/off | not run |
| KD/LwF on/off | not run |
| Gradient projection on/off | not run |
| Routing strategy comparison under identical data | unit-level only |
| Consolidation on/off | not run |
| Pruning on/off | not run |
| Compute-matched variants | not run |

`experiments/ablation_study.py` contains a measured seed-42 runner for a larger variant set, but those historical artifacts are not part of the 3.0 multi-seed protocol and are not re-cited here.

## 5. Required for a Credible Ablation

1. Compute/token-matched budgets.
2. At least 5 seeds.
3. One-factor-at-a-time toggles.
4. Real held-out data.
5. Real pre-trained checkpoint.
6. Statistical test appropriate to the sample size.
7. Pre-registered metrics.
8. Independent reproduction.

## 6. Reporting Rule

Any future ablation must:

- include negative and null results;
- state the number of seeds;
- state the exact variant configuration;
- avoid attributing causality from cumulative comparisons;
- label synthetic results as synthetic.

## 7. Verification

```bash
python -m experiments.protocol_demo
pytest tests/scientific/test_ablation_measured.py -q
```

## 8. Limitations

- No factorial attribution.
- No real model.
- No compute matching.
- No human evaluation.
- Only three seeds.
- Cumulative variants confound multiple changes.
