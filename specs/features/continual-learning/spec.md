# Feature Spec: Continual Learning Engine

## Problem
The repository claimed continual learning but implemented no EWC, replay, distillation or forgetting evaluation.

## Expected Behavior
- **EWC:** diagonal Fisher estimation, anchor snapshot, non-negative penalty, state persistence.
- **Replay:** bounded capacity/bytes, content dedup, domain-balanced sampling, JSONL persistence.
- **Distillation:** temperature-scaled token-weighted KL with label masking and shape validation.
- **Forgetting:** per-task loss matrix; forgetting, BWT and FWT; loss convention documented.

## Inputs / Outputs
- Batches `{input_ids, attention_mask, labels}`, samples `{prompt,target,domain}`.
- Outputs: penalty tensor, replay samples, KL tensor, `ForgettingReport`.

## Interfaces
`ElasticWeightConsolidation`, `ReplayBuffer`, `distillation_loss`, `ForgettingEvaluator`, `ContinualLearningEngine`.

## Constraints
- Metrics assume loss (lower is better); mixing accuracy is forbidden.
- No NaN acceptance.
- Replay must not silently return zero when history exists.

## Edge Cases
No history, duplicate prompts, capacity 1, empty batches, identical logits, mismatched shapes, single-task matrix.

## Acceptance Criteria
- **AC-17:** EWC penalty exact and non-negative.
- **AC-18:** replay deduplicates, balances and respects capacity.
- **AC-19:** forgetting/BWT/FWT deterministic.
- **AC-20:** distillation is zero for identical distributions and positive otherwise.

## Tests
`tests/unit/test_continual_learning.py`.

## Risks
The default `AutonomousTrainer` does not yet apply EWC/replay automatically; this is tracked as `TD-02` and documented as experimental.
