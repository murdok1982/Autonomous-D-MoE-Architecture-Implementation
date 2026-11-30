# Expert Consolidation — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Redundancy detection, functional signatures, Fisher-weighted merge, validated rollback.
- **Implementation:** `dynamic_moe_system/consolidation/strategies.py`, `consolidation/__init__.py`
- **Verification:** `pytest tests/unit/test_consolidation_strategies.py -q`
- **Limitations:** Merge is interpolation; no real-model quality benchmark; functional similarity is probe-dependent.

---

## 1. Purpose

Consolidation reduces expert count when two experts behave similarly. It must not merge experts that are functionally distinct, and it must be reversible.

## 2. Signals

| Signal | Function | Meaning |
| :--- | :--- | :--- |
| Activation signature | `activation_signature()` | Router activation statistics per expert |
| Activation similarity | `activation_similarity()` | Similarity of activation profiles |
| Functional behavior | `functional_behavior()` | Output behavior with an expert masked |
| Functional similarity | `functional_similarity()` | Agreement of behavior under masking |
| Fisher-weighted merge | `fisher_weighted_merge()` | Merge proportional to Fisher importance |

`FunctionalSignature` stores mask, activation and output statistics.

## 3. Validated Consolidation

`FunctionalConsolidation.consolidate()`:

1. Compute signatures for candidate pairs.
2. Reject pairs below similarity threshold.
3. Snapshot the adapter.
4. Merge weights (Fisher-weighted or simple interpolation).
5. Evaluate with a caller-provided validation callback.
6. Accept if the metric does not regress beyond tolerance.
7. Otherwise roll back and return a rejection.

`ConsolidationEngine.merge_with_validation()` provides the older simpler path with rollback.

## 4. Failure Behavior

| Failure | Result |
| :--- | :--- |
| Dissimilar experts | Rejected without mutation |
| Merge exception | Rollback |
| Validation regression | Rollback |
| Missing Fisher data | Equal weights |
| Invalid expert indices | Index error |

## 5. Evidence

Tests assert:

- signatures are measured, not fabricated;
- dissimilar experts are rejected with no tensor mutation;
- Fisher merge with validation rolls back on failure.

## 6. Limitations

- Merge is an interpolation, not task-vector arithmetic.
- Fisher weights come from available statistics; missing values fall back to equal weights.
- Functional probes are synthetic and small.
- No real-model consolidation quality measurement.
- Router behavior after merge is not re-optimized.
- No automatic consolidation scheduling.

## 7. Verification

```bash
pytest tests/unit/test_consolidation_strategies.py -q
```
