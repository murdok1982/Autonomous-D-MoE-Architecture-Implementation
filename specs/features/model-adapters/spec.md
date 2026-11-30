# Feature Spec: Model Adapter Framework

## Problem
Synthetic modular experts and real fused MoE weights were handled by different, partially incompatible code paths. Compatibility was claimed without test evidence.

## Expected Behavior
- `MoEAdapter` defines topology, add/remove, freeze, integrity and persistence contracts.
- `ModularMoEAdapter` handles `ModuleList` experts and `DynamicRouterGate`.
- `FusedTensorMoEAdapter` handles packed 3D `gate_up_proj`/`down_proj` (Qwen2-MoE, Mixtral).
- `Qwen2MoeAdapter`/`MixtralAdapter` declare architecture-specific capabilities.
- Capability records list supported operations, limitations, transformers range and test evidence.
- Native fused routers are preserved on load; modular dynamic routers are reconstructed from metadata.

## Inputs / Outputs
Input: model. Output: adapter; capability record; checkpoint metadata.

## Constraints
- No compatibility claim without a load/modify/infer/persist test.
- No remote code.
- No silent unsupported operation.

## Edge Cases
Unknown architecture, zero MoE blocks, inconsistent expert counts, fused router class, missing metadata.

## Acceptance Criteria
- **AC-24/AC-29:** declared capabilities are test-backed; unsupported operations raise; Qwen round-trip preserves weights and output.

## Tests
`tests/integration/test_adapter_capabilities.py`, `tests/integration/test_router_roundtrip.py`, `tests/test_real_moe_adapter.py`.

## Risks
Validated only with tiny local Qwen/Mixtral configurations, not production multi-billion checkpoints.
