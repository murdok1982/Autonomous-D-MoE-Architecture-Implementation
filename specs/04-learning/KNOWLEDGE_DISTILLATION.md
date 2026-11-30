# Knowledge Distillation — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** KD and LwF from a pre-surgery teacher snapshot.
- **Implementation:** `continual_learning/engine.py`, `continual_learning/forgetting.py`
- **Verification:** `tests/unit/test_continual_learning.py::test_distillation_loss_properties`
- **Limitations:** Synthetic teacher/student; no real-model distillation quality benchmark.

---

## 1. Purpose

After adding a new expert, the model should preserve the previous model's behavior. D-MoE snapshots the model before surgery and uses it as a teacher for the candidate.

## 2. Teacher Snapshot

`ContinualLearningEngine.snapshot_teacher()`:

- deep-copies the model;
- sets it to eval mode;
- disables gradients.

`clear_teacher()` releases it. The teacher is never trained or promoted.

## 3. Loss

`distillation_loss(student_logits, teacher_logits, temperature, alpha)` combines:

- KL divergence between softened distributions;
- optional hard-label cross-entropy.

The auxiliary loss is added to the training loss only when the corresponding config switch is enabled.

## 4. Configuration

| Field | Default | Meaning |
| :--- | ---: | :--- |
| `enable_distillation` | true | Teacher KD |
| `enable_lwf` | false | LwF variant |
| `distillation_temperature` | 2.0 | Softening temperature |
| `distillation_alpha` | 0.5 | KD weight |

## 5. LwF

LwF uses the same teacher snapshot but emphasizes preserving the previous task's predictions without requiring stored labels for old data. It is off by default because it requires careful tuning and adds compute.

## 6. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| No teacher snapshot | Distillation skipped |
| Shape mismatch | Error |
| NaN logits | Loss becomes NaN; trainer rollback |
| Teacher on different device | Caller error |

## 7. Evidence

`test_distillation_loss_properties` checks non-negativity, temperature behavior and identity when student equals teacher.

## 8. Limitations

- No real-model KD experiment.
- Temperature and alpha are defaults, not tuned.
- Teacher snapshot doubles memory during training.
- Distillation cannot recover information the student architecture cannot represent.
- No comparison against replay-only or EWC-only on a real benchmark.

## 9. Verification

```bash
pytest tests/unit/test_continual_learning.py::test_distillation_loss_properties -q
```
