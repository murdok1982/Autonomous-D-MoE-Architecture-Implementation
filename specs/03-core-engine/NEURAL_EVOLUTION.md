# Neural Evolution — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED` on synthetic adapters
- **Scope:** Mutation, split, meta-strategy selection and evolution-cycle orchestration.
- **Implementation:** `dynamic_moe_system/evolution/{access,mutate,split,meta,engine}.py`
- **Verification:** `pytest tests/unit/test_evolution_operations.py -q`
- **Limitations:** No real-model evolution benchmark; split uses 2-means; reward is heuristic.

---

## 1. Operations

| Operation | Module | Effect |
| :--- | :--- | :--- |
| `mutate` | `mutate.py` | Scale, add noise or sparsify an expert |
| `split` | `split.py` | Add a child expert from a router-separated subset |
| `prune` | `prune.py` | Remove a low-utility expert after quarantine |
| `merge` | `consolidation/strategies.py` | Combine functionally similar experts |
| `select_strategy` | `meta.py` | Choose an operation using bandit feedback |

## 2. Mutation

Kinds:

- `scale`: `tensor *= (1 + strength)`;
- `noise`: Gaussian noise normalized to `strength * ||tensor||`;
- `dropout_sparsify`: zero the smallest `fraction` of absolute values.

Safety:

1. Snapshot the expert across every layer.
2. Apply the change.
3. Measure `||delta|| / ||original||` per tensor.
4. If any exceeds `max_relative_delta`, restore the snapshot and return `applied=False`.
5. Otherwise store the snapshot for exact `revert()`.

**Guarantee:** a valid revert restores bit-exact prior tensors (tested).

## 3. Split

Algorithm:

1. Capture router logits on a probe loader.
2. Softmax over experts.
3. Keep tokens where the source expert is in the top-2.
4. Run 2-means on those probability vectors.
5. Compute separation `1 - within/total`; require `>= min_separation` and minimum cluster sizes.
6. Snapshot the adapter.
7. Add an expert slot, clone the source with small noise.
8. Optionally train the candidate.
9. Evaluate baseline and candidate loss.
10. Accept only if `gain >= min_gain` and retention is within tolerance.
11. On failure, roll back the full adapter snapshot.

**Limitation:** k-means separation is a proxy for “sub-specialization”, not proof of a new skill.

## 4. Strategy Selection

`MetaLearner` supports:

- `ucb`: `mean + alpha * sqrt(log(total)/n)`;
- `epsilon_greedy`: explore with probability epsilon;
- `greedy`: best mean.

Rewards are recorded per strategy with metadata. The evolution engine composes a **quality-first reward**: quality improvement dominates, while throughput or cost gains cannot compensate for quality loss.

## 5. Evolution Cycle

`EvolutionEngine`:

- selects a strategy;
- executes at most `max_operations_per_cycle`;
- records reward and metrics;
- snapshots state for introspection;
- exposes `mutate`, `split`, `decide_prune`, `prune`, `restore`.

The engine is an orchestrator of operations, not an autonomous scheduler. It does not run a background loop.

## 6. Evidence and Audit

Every operation publishes events (`EXPERT_MUTATED`, `EXPERT_SPLIT`, `EXPERT_QUARANTINED`, `EXPERT_PRUNED`, `EXPERT_RESTORED`) and, when a manager is provided, records a genome mutation.

## 7. Failure Behavior

| Failure | Result |
| :--- | :--- |
| Mutation over bound | Restore + `applied=False` |
| Unknown mutation id | `MutationError` |
| Split separation too low | Rejected, no topology change |
| Split training exception | Full rollback |
| Split gain/retention fail | Full rollback |
| Prune before quarantine | No prune |
| Unknown strategy | ValueError / default |

## 8. Limitations

- No real-model experiment for mutation/split.
- No learned split policy.
- No gradient-based architecture search.
- Reward weights are configured heuristics.
- No cross-process evolution lock.
- Split candidate training is caller-provided; the engine does not train it automatically.

## 9. Verification

```bash
pytest tests/unit/test_evolution_operations.py -q
```

Observed tests: bounded/exact mutation, over-limit rollback, split evidence/forced candidate, quarantine/restore, exploration→exploitation, quality-first reward.
