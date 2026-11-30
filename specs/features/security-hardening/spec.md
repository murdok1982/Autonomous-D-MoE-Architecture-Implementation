# Feature Spec: Security Hardening

## Problem
Checkpoint paths were not restricted, `torch.load` could execute arbitrary pickle code, teacher errors could leak secrets, and there were no security docs/tests.

## Expected Behavior
- Reject `..` components and paths outside allowed roots.
- Allow-list file suffixes; directories allowed for HF checkpoints.
- Prefer safetensors; `torch.load(weights_only=True)` only.
- `trust_remote_code=False`, `local_files_only=True`.
- Redact API keys/bearer tokens from errors and telemetry.
- Document threat model and security test plan.

## Inputs / Outputs
Input: untrusted path/checkpoint/text. Output: validated path, safe tensors, redacted string, or explicit exception.

## Interfaces
`resolve_under_root`, `validate_checkpoint_path`, `load_safetensors_file`, `safe_torch_load`, `redact_secrets`.

## Constraints
- Fail closed.
- No silent fallback to unsafe loaders.
- No secrets in reports.

## Edge Cases
Traversal, absolute outside path, `.exe`, corrupt safetensors, malicious pickle, nested mapping redaction, fake key fixtures.

## Acceptance Criteria
- **AC-26/AC-28:** traversal/outside paths and malicious pickles are rejected; redaction removes credentials.

## Tests
`tests/security/test_checkpoint_security.py`.

## Risks
No independent penetration test and no OS-level sandbox; the project is a local library, not a multi-tenant service.
