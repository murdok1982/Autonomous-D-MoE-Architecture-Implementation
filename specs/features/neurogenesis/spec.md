# Feature Spec: Neurogenesis

## Problem
Creating an expert for every anomalous input causes expert explosion, redundancy and unstable routing. The previous pipeline had no hysteresis or capacity policy.

## Expected Behavior
- Compute a composite novelty score.
- Require a minimum number of evidence items.
- Require N consecutive observations above `create_threshold` (hysteresis).
- Reset the streak when the score falls below `retire_threshold`.
- Block creation when capacity is exhausted.
- Create atomically via the adapter; optionally initialize from base weights plus noise.
- Register the expert with domain, index, state and timestamp.

## Inputs / Outputs
Input: `NoveltyObservation`, current expert count, max experts. Output: `NeurogenesisVerdict` and optional `ExpertCreationResult`.

## Interfaces
`SpecializationAnalyzer`, `ExpertFactory`, `ExpertRegistry`, `ExpertInitializer`.

## Constraints
- No creation on a single deviation.
- No creation above `max_experts` or registry `max_total`.
- Synthetic/initialization provenance must be recorded.

## Edge Cases
Score in neutral band, capacity exactly exhausted, duplicate domain, expert creation failure, registry persistence.

## Acceptance Criteria
- **AC-16:** no expert before patience/evidence; creation after; capacity blocks.
- **AC-23:** clone+noise initializer changes weights from the source expert.

## Tests
`tests/unit/test_neurogenesis.py`.

## Risks
Thresholds are heuristics; they require calibration per model/domain and are not claimed optimal.
