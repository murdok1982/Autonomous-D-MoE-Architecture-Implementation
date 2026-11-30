# EWC — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Diagonal Fisher estimation, EWC penalty, online Fisher merge.
- **Implementation:** `dynamic_moe_system/continual_learning/ewc.py`, `engine.py`
- **Verification:** `tests/unit/test_continual_learning.py::test_ewc_penalty_is_exact_and_non_negative`
- **Limitations:** Diagonal approximation; limited Fisher samples; no real-model validation.

---

## 1. Method

Elastic Weight Consolidation adds a quadratic penalty that discourages changes to parameters important for previous tasks:

```text
L_EWC = (lambda / 2) * sum_i F_i * (theta_i - theta*_i)^2
```

Where `F_i` is the diagonal Fisher information and `theta*_i` is the anchor from the previous task.

## 2. Implementation

`ElasticWeightConsolidation`:

- `_named_trainable()` collects trainable parameters;
- `register_task()` stores current values as anchors;
- `compute_fisher(loader, samples)` estimates diagonal Fisher from squared gradients;
- `penalty()` returns a non-negative scalar tensor;
- `merge_fisher(new_fisher, decay=0.9)` supports online accumulation;
- `state_dict()` / `load_state_dict()` persist anchors and Fisher.

**Exactness:** for zero parameter delta the penalty is exactly zero; for known deltas it matches the formula. This is tested.

## 3. Online Update

`ContinualLearningEngine.update_online_after_training()` merges new Fisher estimates with decay so that older task importance fades gradually. This avoids recomputing the full Fisher from all past data.

## 4. Configuration

| Field | Default | Meaning |
| :--- | ---: | :--- |
| `ewc_lambda` | 0.4 | Penalty strength |
| `fisher_samples` | 16 | Batches used for estimation |
| `online_ewc_decay` | 0.9 | Old Fisher retention |

## 5. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| No registered task | Penalty zero |
| Empty Fisher | Penalty zero |
| NaN gradient | Fisher update skipped or raises per caller |
| Shape mismatch | Tensor error |

## 6. Limitations

- Diagonal Fisher ignores parameter correlations.
- Fisher from a few batches is noisy.
- `lambda` is a default, not tuned per model.
- No comparison against full EWC or online EWC baselines on real data.
- The penalty can slow learning; no automatic schedule exists.

## 7. Verification

```bash
pytest tests/unit/test_continual_learning.py::test_ewc_penalty_is_exact_and_non_negative -q
```
