# Replay Memory — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Deduplicated, domain-balanced, bounded replay buffer.
- **Implementation:** `dynamic_moe_system/continual_learning/replay.py`
- **Verification:** `tests/unit/test_continual_learning.py::test_replay_is_deduplicated_balanced_and_bounded`
- **Limitations:** Synthetic data; capacity/byte estimates; no real-model replay study.

---

## 1. Purpose

Replay reduces catastrophic forgetting by mixing samples from previous tasks into current training. The buffer must avoid duplicates, preserve domain balance and respect memory limits.

## 2. Data Model

`ReplaySample`:

- `key`: content-derived identity used for deduplication;
- `approx_bytes`: estimated storage;
- `payload`: tokenized fields and metadata.

`ReplayBuffer`:

- `capacity` (default 512) and optional `max_bytes`;
- `add()` / `add_many()`;
- `sample(n, balanced=True, seed=None)`;
- `domains()`;
- `save()` / `load()` JSON;
- `clear()`.

## 3. Balancing

`sample(n, balanced=True)` allocates selections across domains rather than sampling uniformly. This prevents a high-volume domain from dominating replay.

## 4. Deduplication

`add()` rejects samples whose `key` already exists. `add_many()` reports how many were accepted.

## 5. Eviction

`_evict_if_needed()` removes oldest samples until both capacity and byte budget are satisfied. Eviction is deterministic for a given insertion order.

## 6. Integration

`ContinualLearningEngine.augment_experiences(new_samples)` mixes new samples with replay samples. Replay is added only from committed tasks, never from the current unvalidated batch.

## 7. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| Duplicate key | Rejected |
| Capacity exceeded | Oldest evicted |
| Byte budget exceeded | Oldest evicted |
| Empty sample | Rejected |
| Corrupt load file | Error |

## 8. Limitations

- `approx_bytes` is an estimate, not exact tensor storage.
- Balancing is per-domain count, not per-task difficulty.
- No prioritized replay.
- No reservoir sampling over an unbounded stream.
- Save/load is JSON, not safetensors; large tokenized payloads may be inefficient.
- No real-model evaluation of replay effectiveness.

## 9. Verification

```bash
pytest tests/unit/test_continual_learning.py::test_replay_is_deduplicated_balanced_and_bounded -q
```
