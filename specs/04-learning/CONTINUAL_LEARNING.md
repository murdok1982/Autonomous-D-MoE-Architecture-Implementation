# Continual Learning — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`; trainer integration tested
- **Scope:** Combined EWC, replay, KD/LwF, gradient projection, task/drift detection, retention metrics.
- **Implementation:** `dynamic_moe_system/continual_learning/engine.py`, `ewc.py`, `replay.py`, `forgetting.py`; `autonomous_trainer.py`
- **Verification:** `pytest tests/unit/test_continual_learning.py tests/integration/test_continual_trainer.py -q`
- **Limitations:** Synthetic tasks only; no real-model forgetting benchmark; detectors are heuristics.

---

## 1. Design

`ContinualLearningEngine` composes techniques behind per-technique switches in `ContinualConfig`:

| Switch | Default | Technique |
| :--- | :--- | :--- |
| `enable_ewc` | true | Online Elastic Weight Consolidation |
| `enable_replay` | true | Stratified replay buffer |
| `enable_distillation` | true | Teacher KD |
| `enable_lwf` | false | Learning without Forgetting |
| `enable_gradient_projection` | false | Diagonal projection approximation |

The engine is wired into `AutonomousTrainer.train_cycle()`.

## 2. Training Integration

Before surgery:

1. Resolve an explicit validation loader.
2. Leakage-check train vs validation content keys.
3. If strict mode and no holdout, block.
4. Build replay batches from committed tasks for Fisher estimation.
5. `prepare_task()` updates EWC anchors and snapshots the teacher when needed.

During training:

6. Add expert slot; freeze base experts.
7. Compute token-weighted NLL plus router loss.
8. Add EWC penalty, replay samples and KD/LwF auxiliary loss when enabled.
9. Optionally project gradients.
10. Track task losses and boundaries.

After training:

11. Evaluate holdout if available.
12. Record task losses and compute forgetting/retention.
13. Promote only through policy gates.

## 3. Batch Construction

`build_batch(new_samples, seed)` mixes:

- new samples;
- replay samples (domain-balanced if requested);
- optional teacher outputs.

`augment_experiences()` is the trainer-facing path.

## 4. Technique Usage Accounting

`technique_usage` counts how often each technique actually contributed a non-zero term. This prevents claiming EWC/replay were active when their switches were off or they had no data.

## 5. State

`state_dict()` / `load_state_dict()` persist:

- EWC Fisher and anchors;
- replay contents;
- forgetting records;
- technique counters.

## 6. Failure Behavior

| Condition | Result |
| :--- | :--- |
| No validated samples | `skipped` |
| Leakage | `blocked: data_leakage` |
| Strict mode without holdout | `blocked: independent_validation_dataset_required` |
| Anchor failure | Rollback |
| NaN/Inf loss | Rollback |
| No trainable parameters | Rollback |
| Validation regression | Rollback or reject per trainer policy |

## 7. Evidence

`tests/unit/test_continual_learning.py` covers EWC exactness, replay dedup/balance/bounds, forgetting determinism, distillation properties and component composition.

`tests/integration/test_continual_trainer.py` covers explicit holdout, strict mode, leakage and unverified status.

## 8. Limitations

- No real task sequence or real model.
- No measurement that EWC/replay improve retention on a real benchmark.
- Teacher snapshot increases memory.
- Fisher uses limited samples.
- Drift/boundary thresholds are not tuned.
- Gradient projection is diagonal only.

## 9. Verification

```bash
pytest tests/unit/test_continual_learning.py tests/integration/test_continual_trainer.py -q
```
