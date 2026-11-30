# Threat Model — D-MoE 2.0

## 1. Assets
- Model weights and checkpoints.
- Base-parameter integrity claims.
- Teacher API credentials.
- Training buffer and experiment registry.
- Scientific conclusions and validation state.

## 2. Actors
- Local researcher/operator (trusted).
- Untrusted checkpoint or dataset author.
- External teacher API (semi-trusted).
- Accidental misuse by a well-intentioned user (mislabeling synthetic as real).

## 3. Trust boundaries
```
CLI/user ──► filesystem/checkpoint ──► PyTorch/Transformers
   │
   └──► teacher API ──► response parser ──► buffer ──► training
```

## 4. Threats and controls

| ID | Threat | STRIDE | Control |
| :--- | :--- | :--- | :--- |
| T-01 | Path traversal reads arbitrary files | Information disclosure | `resolve_under_root`, `validate_checkpoint_path` |
| T-02 | Malicious pickle executes code | Elevation of privilege | Safetensors preferred, `weights_only=True`, no remote code |
| T-03 | Corrupt checkpoint produces NaN weights | Tampering | Finite/non-zero validation + exact fingerprint |
| T-04 | Partial surgery corrupts a checkpoint | Tampering/DoS | Atomic snapshots + rollback + postconditions |
| T-05 | Base weights drift silently | Tampering | Exact byte fingerprint + training gate |
| T-06 | Mock teacher presented as real | Spoofing | Explicit classes, provenance fields, mode checks |
| T-07 | Credential leakage in logs | Information disclosure | Redaction + no secrets in records |
| T-08 | Experiment metrics edited | Repudiation | Immutable registry, measured-only, duplicate rejection |
| T-09 | Dataset contamination inflates metrics | Tampering | Split hashes, dedup, contamination rejection |
| T-10 | Expert explosion / resource exhaustion | DoS | Hysteresis, max experts, registry cap, RAM/VRAM planner |
| T-11 | Pruning removes critical rare expert | Tampering/availability | Frequency+utility agreement, protected set |
| T-12 | Buffer race corrupts JSONL | Tampering | Process lock + file lock + atomic replace |
| T-13 | Overclaiming validation status | Repudiation | Evidence-gated enum, `assert_claim` |

## 5. Out of scope
- Multi-tenant authn/authz (no server).
- Container escape.
- Supply-chain compromise of PyPI beyond `pip-audit`.
- Adversarial perturbations of model inputs.
- Side-channel attacks.

## 6. Residual risks
See `specs/00-audit/RISK_REGISTER.md` (R-09, R-11, R-16).
