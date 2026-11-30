# Expert Pruning — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Multi-factor utility, quarantine, protected experts, archive/restore.
- **Implementation:** `dynamic_moe_system/evolution/prune.py`
- **Verification:** `pytest tests/unit/test_evolution_operations.py -q`
- **Limitations:** Utility weights are heuristics; restore changes index; no real-model pruning benchmark.

---

## 1. Why Not Frequency-Only

An expert may activate rarely but be critical for a rare domain. Frequency-only pruning can remove it. D-MoE 3.0 combines multiple signals and requires persistence over time.

## 2. Utility Score

`ExpertUtilityEvidence`:

| Field | Meaning |
| :--- | :--- |
| `activation_frequency` | How often routed to |
| `marginal_loss_contribution` | Loss increase when removed |
| `specialization_score` | Domain specificity |
| `validation_gain` | Measured holdout contribution |
| `redundancy` | Similarity to other experts |
| `resource_cost` | Compute/memory cost |
| `rare_domain` | Protection bonus |
| `protected` | Hard protection |

`ExpertUtilityScorer.score()`:

```text
positive = w_act * activation + w_loss * marginal_loss
         + w_spec * specialization + w_gain * validation_gain
negative = w_red * redundancy + w_cost * resource_cost
utility  = clamp(positive - negative + rare_bonus, 0, 1)
```

Default weights come from `UtilityConfig`.

## 3. Quarantine

`QuarantineManager` persists per-expert below-threshold cycles in JSON:

- `observe(expert_id, utility, below_threshold)` increments or clears;
- `cycles(expert_id)`;
- `clear(expert_id)`;
- pruning only at `required_cycles` (default 2).

This gives an operator a recovery window between suspicion and removal.

## 4. Pruning

`ExpertPruner.prune()`:

1. Capture expert tensors across all layers.
2. Save an archived safetensors artifact.
3. Remove the expert from all layers.
4. Publish `EXPERT_QUARANTINED` / `EXPERT_PRUNED`.
5. Return `PruneResult` with archive path.

If removal fails, the adapter rolls back.

## 5. Restore

`restore(archived_expert_id, domain)`:

1. Load archived tensors.
2. Add an expert slot.
3. Restore tensors at the new index.
4. Return metadata.
5. Publish `EXPERT_RESTORED`.

**Functional, not bit-identical routing:** restoring at a new index can change which tokens route to the expert because gate weights are not restored into the same position.

## 6. Decision States

`PruneDecision.action` is `keep`, `quarantine` or `prune`.

- `keep`: utility high or protected.
- `quarantine`: below threshold, cycles < required.
- `prune`: below threshold, cycles >= required, not protected.

## 7. Failure Behavior

| Condition | Result |
| :--- | :--- |
| Protected expert | Never pruned |
| Rare domain | Bonus applied |
| Cycles insufficient | Quarantine only |
| Archive write fails | No removal |
| Remove fails | Adapter rollback |
| Archive corrupt on restore | Error; no partial insert |

## 8. Limitations

- Utility weights are not learned.
- No real-model evidence that pruning preserves quality.
- Quarantine state is per-file and process-local.
- No automatic post-prune router recalibration.
- Restored expert may not recover original routing share.

## 9. Verification

```bash
pytest tests/unit/test_evolution_operations.py -q
```

Observed: pruning requires quarantine and is restorable.
