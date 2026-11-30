# Meta-Learning — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED` (bandit strategy selection)
- **Scope:** Strategy selection for evolution operations using UCB, epsilon-greedy or greedy.
- **Implementation:** `dynamic_moe_system/evolution/meta.py`, `evolution/engine.py`
- **Verification:** `pytest tests/unit/test_evolution_operations.py -q`
- **Limitations:** **Not neural meta-learning.** No learned optimizer, no MAML, no few-shot adaptation.

---

## 1. Terminology Correction

In D-MoE 3.0, "meta-learning" means **meta-level strategy selection**: choosing which evolution operation to try next based on past rewards. It is a multi-armed bandit, not gradient-based meta-learning.

This document deliberately avoids claiming:

- learned initialization;
- MAML/Reptile;
- few-shot task adaptation;
- learned optimizers;
- neural architecture search.

## 2. Strategies

`EvolutionStrategy` (actual enum values):

- `CREATE`
- `SPLIT`
- `MUTATE`
- `MERGE`
- `MAINTAIN`
- `ROUTING`

`MetaLearner` maintains per-strategy counts, total reward and mean reward.

## 3. Selection Algorithms

### UCB

```text
score = mean_reward + alpha * sqrt(log(total_pulls) / pulls)
```

Unpulled strategies are tried first.

### Epsilon-greedy

With probability `epsilon`, choose a random strategy; otherwise choose the best mean.

### Greedy

Always choose the best mean; ties broken deterministically.

`strategy_selector` in `EvolutionConfig` selects the algorithm.

## 4. Rewards

`EvolutionEngine.composite_reward()` is quality-first:

- quality improvement is the dominant term;
- throughput or cost gains are penalized if quality drops;
- the reward is recorded with metrics for audit.

This encodes the project rule that speed must not buy quality loss.

## 5. Persistence

`MetaLearner` persists stats to JSON atomically. Counts and means survive restarts.

## 6. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| No strategies available | Error or default |
| All pulls zero | UCB explores |
| NaN reward | Rejected/ignored by caller |
| Corrupt stats file | Load error |

## 7. Evidence

Tests:

- `test_meta_learner_explores_then_exploits`;
- `test_evolution_reward_never_trades_quality_for_throughput`.

## 8. Limitations

- No contextual bandit; strategy choice ignores model/task context.
- No confidence bounds beyond UCB heuristic.
- Reward shaping is manual.
- No real-model evaluation of strategy selection benefit.
- No exploration budget guarantee.
- Not transferable across models without resetting stats.

## 9. Verification

```bash
pytest tests/unit/test_evolution_operations.py -q
```
