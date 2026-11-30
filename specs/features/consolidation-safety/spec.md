# Feature Spec: Consolidation & Pruning Safety

## Problem
Pruning used low activation frequency as the primary signal, which can delete a rare but high-value domain expert. Merges were not validated and could not be rolled back.

## Expected Behavior
- Detect redundancy with cosine similarity over expert parameter vectors.
- Merge target/prune experts on all layers.
- Measure a caller-supplied metric before/after.
- Roll back structure and tensors if the metric degrades beyond tolerance.
- Pruning requires **both** low frequency and low multi-factor utility.
- Callers can protect experts or supply measured validation gains / loss reductions.

## Inputs / Outputs
Input: layer/index, evaluator closure, tolerance, protected set. Output: `ConsolidationResult` / GC report with prune details.

## Constraints
- Foundational experts 0 and 1 are immutable.
- No deletion before validation.
- No success report on partial merge.

## Edge Cases
Metric equal/worse, evaluator raising, identical experts, max capacity, protected index, utility above threshold.

## Acceptance Criteria
- **AC-22:** a worse merge is rolled back exactly; a safe merge is committed on all layers.
- **AC-24:** a low-frequency expert with high validation gain survives; protected experts never pruned.

## Tests
`tests/unit/test_consolidation_safety.py`, `tests/test_consolidator_utility.py`, `tests/test_pipeline.py`.

## Risks
Merging uses weight interpolation, not task-vector arithmetic. This is documented and not claimed as task arithmetic.
