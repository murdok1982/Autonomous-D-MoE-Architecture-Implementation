# Feature Spec: Hardware-Adaptive Execution

## Problem
Training configuration assumed a fixed batch size and could implicitly rely on CUDA being present.

## Expected Behavior
- Detect device type, VRAM/RAM, dtype support.
- Produce a plan with batch size, gradient accumulation, mixed precision, gradient checkpointing, quantization declaration and CPU offload.
- CPU path is fully functional and uses RAM budgets.
- Never assume CUDA; never claim quantization support that is not implemented (`quantization="none"`).

## Inputs / Outputs
Input: parameter count, sequence length, requested batch, config, hardware profile. Output: `ResourcePlan`.

## Constraints
- Batch >= 1.
- Gradient accumulation compensates for reduced batch.
- Notes explain the derivation.

## Edge Cases
No GPU, tiny RAM, huge model, requested batch > memory, zero parameters/sequence length.

## Acceptance Criteria
- **AC-25:** CPU plan is functional, mixed precision `none`, note present.
- **AC-26:** large model reduces batch and increases accumulation.

## Tests
`tests/unit/test_execution_planner.py`.

## Risks
Activation memory estimate is conservative/heuristic; profiling is required before production capacity planning.
