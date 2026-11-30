# Feature Spec: Scientific Benchmark Engine

## Problem
Ablation gains were hardcoded, results had no seed/dataset/hardware provenance, and metrics could be manually edited.

## Expected Behavior
- Every run records `experiment_id`, timestamp, model, checkpoint, dataset id/version, seed, hardware, configuration, metrics, execution time, validation status, limitations and `metrics_source`.
- Only `metrics_source="measured"` is accepted.
- Registry is append-only; duplicate IDs are rejected.
- Statistical summaries include n, mean, std, 95% CI.
- Ablation has six variants, no hardcoded gain, and reports negative results honestly.
- Datasets have train/validation/test splits, dedup, contamination checks and content hash.

## Inputs / Outputs
Input: model/tokenizer/dataset/config/seed. Output: JSON report + immutable JSONL registry.

## Interfaces
`ExperimentRecord`, `ExperimentRegistry`, `summarize`, `run_ablation_study`, `DatasetBuilder`.

## Constraints
- No fabricated metrics.
- No train/test prompt overlap.
- Synthetic provenance must be explicit.

## Edge Cases
Duplicate experiment, non-measured metrics, missing test split, duplicate samples, contamination, zero gains.

## Acceptance Criteria
- **AC-05/AC-25:** record fields complete; duplicate rejected; synthetic status capped.
- **AC-07:** splits disjoint and deduplicated.
- **AC-27:** teacher-only local model gain is exactly zero, measured.

## Tests
`tests/scientific/test_experiment_registry.py`, `tests/scientific/test_ablation_measured.py`, `tests/unit/test_datasets.py`.

## Risks
Synthetic templated data cannot support generalisation claims; multi-seed CI and real corpora are required for `BENCHMARK_VALIDATED`.
