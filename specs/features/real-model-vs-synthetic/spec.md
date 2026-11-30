# Feature Spec: Real Model vs Synthetic Mode

## Problem
The previous “real” experiment instantiated a randomly initialised Qwen2-MoE and labelled it real. This invalidated all scientific claims derived from it.

## Expected Behavior
- `synthetic_mode` builds a random architecture, records `is_pretrained=False`, and cannot be reported as real.
- `real_model_mode` requires a local checkpoint directory with `config.json`, loads weights with `trust_remote_code=False`, verifies finite/non-zero weights and computes an exact fingerprint.
- The mode, checkpoint path, fingerprint, tokenizer source and limitations are persisted with every result.
- A fingerprint mismatch aborts loading.

## Inputs / Outputs
- Input: `mode`, `model_id_or_path`, optional tokenizer, optional expected fingerprint, allowed roots.
- Output: `LoadedModel(model, tokenizer, provenance, adapter)`.

## Interfaces
`dynamic_moe_system.model_integration.loader.load_model`, `ModelProvenance`, `ModelProvenanceError`, `resolve_model_mode`.

## Constraints
- No network access by default (`local_files_only=True`).
- No synthetic tokenizer in real mode.
- No claim of language ability for random weights.

## Edge Cases
- Missing path, missing `config.json`, non-directory file, zero/NaN weights, fingerprint mismatch, tokenizer missing.

## Acceptance Criteria
- **AC-01:** real mode loads a checkpoint and records provenance with a 64-char fingerprint; state matches the original checkpoint.
- **AC-02:** real mode without a checkpoint raises `ModelProvenanceError`.
- **AC-03:** synthetic mode is never marked pretrained.

## Tests
`tests/unit/test_model_loader.py`.

## Risks
A random checkpoint saved by a user can still be technically “loaded from checkpoint”; the report records the limitation and does not upgrade scientific status beyond `REAL_MODEL_VALIDATED`.
