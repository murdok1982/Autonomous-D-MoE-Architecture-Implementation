# Feature Spec: Persistence, Integrity & Atomicity

## Problem
- `DynamicRouterGate` could not round-trip through `state_dict`/`load_state_dict`.
- Multi-layer add/remove could leave a partially modified model.
- Base hash cast to float32 and depended on `requires_grad`, hiding precision changes and excluding fused base slices.

## Expected Behavior
- `DynamicRouterGate` saves `weight`/`bias`, splits them on load, and rejects shape mismatches.
- Adapter sidecar metadata records router class, row counts, expert count and base fingerprint.
- `add_expert_all_layers` / `remove_expert_all_layers` snapshot, validate postconditions and roll back structure+config+tensors on any failure. `remove` returns `False` after rollback, never partial success.
- Integrity hash covers name, shape, dtype and original bytes over structurally protected base slices (non-MoE params + all but the newest expert/router row).
- Training verifies the snapshot before commit.

## Inputs / Outputs
Input: model/adapter, checkpoint path. Output: new index / bool, metadata, `IntegrityVerification`.

## Constraints
- No float32 casting for integrity.
- No success return on partial removal.
- Checkpoints remain compatible with `nn.Linear` HF models.

## Edge Cases
Failure in layer k, mismatched expert counts, config drift, removed expert absent, fused router class, bf16 bit flip.

## Acceptance Criteria
- **AC-12:** router/weights round-trip exactly.
- **AC-13:** injected failure restores exact previous state.
- **AC-14:** one-bit change changes the fingerprint.
- **AC-15:** base hash does not depend solely on `requires_grad`.

## Tests
`tests/integration/test_router_roundtrip.py`, `tests/unit/test_atomic_surgery.py`, `tests/unit/test_integrity.py`.

## Risks
Fused shared tensors cannot be physically frozen slice-wise; protection uses masked gradients + zero weight decay + integrity gate.
