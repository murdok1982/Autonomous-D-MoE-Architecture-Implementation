# Feature Spec: Expert Lifecycle

## Problem
Experts had no explicit state, no valid transitions and no way to retire an expert without losing it permanently.

## Expected Behavior
States: `CREATED`, `INITIALIZED`, `TRAINING`, `EVALUATING`, `ACTIVE`, `FROZEN`, `MERGING`, `PRUNING`, `RETIRED`, `RECOVERABLE`.
- Only declared transitions are allowed.
- Retirement saves a safetensors checkpoint before state change.
- Recovery restores exact expert weights and returns to `ACTIVE`.
- Registry persists atomically and enforces a retired-expert limit.

## Inputs / Outputs
Input: expert id, adapter/model, target state. Output: lifecycle record, checkpoint path.

## Interfaces
`ExpertLifecycleManager.register/transition/retire/recover`, `ExpertState`, `VALID_TRANSITIONS`.

## Constraints
- No skipping states.
- No retirement without checkpoint.
- No recovery if index is missing or checkpoint is corrupt.

## Edge Cases
Illegal `ACTIVE -> TRAINING`, retired limit, missing checkpoint, expert index absent in a layer, restart persistence.

## Acceptance Criteria
- **AC-21:** illegal transitions raise; retirement is reversible; restored tensors match exactly.

## Tests
`tests/unit/test_lifecycle.py`.

## Risks
The lifecycle manager is not yet automatically wired into consolidation pruning; integration remains an explicit operator action.
