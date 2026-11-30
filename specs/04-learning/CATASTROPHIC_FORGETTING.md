# Catastrophic Forgetting — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED` (metrics); no real-model forgetting benchmark
- **Scope:** Definition, measurement, retention and reporting.
- **Implementation:** `continual_learning/forgetting.py`, `engine.py`, `autonomous_trainer.py`
- **Verification:** `tests/unit/test_continual_learning.py::test_forgetting_metrics_are_deterministic`
- **Limitations:** Synthetic tasks; limited task count; no human evaluation.

---

## 1. Definition

Catastrophic forgetting is the degradation of performance on earlier tasks after learning a new task. D-MoE measures it as the change in per-task loss before and after a training cycle.

## 2. Metrics

For each task `t` with initial loss `L_t^0` and current loss `L_t^now`:

```text
forgetting_t = max(0, L_t^now - L_t^0)
retention_t  = 100 * L_t^0 / L_t^now        (bounded/reported as configured)
```

Aggregates:

- mean forgetting;
- mean retention;
- per-task table.

`ForgettingReport` stores task names, initial/current losses and derived values.

## 3. Measurement Protocol

1. Before training, evaluate every known task and record initial performance.
2. Train on the new task.
3. Re-evaluate all tasks.
4. Record `(after_task_index, task, loss)`.
5. Compute the report.

`AutonomousTrainer` does this when task loaders are provided. Without task loaders, no forgetting claim is made.

## 4. Evidence

`test_forgetting_metrics_are_deterministic` verifies deterministic computation from a fixed loss sequence.

The multi-seed synthetic protocol reports `retention_pct`:
- static: 100.0 ± 0.0;
- dynamic expert: 99.983333 ± 0.028868;
- full D-MoE: 99.956667 ± 0.075056.

These values show near-perfect retention on a tiny synthetic task; they do **not** demonstrate retention on a real model or a long task sequence.

## 5. Mitigations and Their Limits

| Technique | Intended effect | Actual evidence |
| :--- | :--- | :--- |
| EWC | Penalize important parameter drift | Unit-tested penalty; no real benchmark |
| Replay | Rehearse old samples | Buffer tests; no real benchmark |
| KD/LwF | Preserve old outputs | Loss property tests; no real benchmark |
| Frozen base experts | Protect shared/base weights | Integrity tests; no long-run study |

## 6. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| No initial performance recorded | Task omitted from report |
| No tasks | Empty report |
| NaN loss | Trainer rollback before reporting |
| Missing task loader | No forgetting evaluation |

## 7. Limitations

- No real task sequence.
- No long-horizon forgetting measurement.
- No per-domain stratification beyond task labels.
- No comparison to a no-mitigation baseline on a real model.
- The synthetic protocol's 100% retention is a property of the tiny task, not evidence of method superiority.

## 8. Verification

```bash
pytest tests/unit/test_continual_learning.py::test_forgetting_metrics_are_deterministic -q
python -m experiments.protocol_demo
```
