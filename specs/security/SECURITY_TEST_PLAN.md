# Security Test Plan — D-MoE 2.0

## Automated suite

```bash
pytest tests/security/ -v
pytest tests/unit/test_atomic_surgery.py -v
pytest tests/unit/test_integrity.py -v
pytest tests/unit/test_buffer_hardening.py -v
```

## Cases

| ID | Case | Expected |
| :--- | :--- | :--- |
| SEC-01 | `../etc/passwd` as checkpoint | `UnsafePathError` |
| SEC-02 | Path outside `allowed_roots` | `UnsafePathError` |
| SEC-03 | `.exe` checkpoint suffix | `UnsafePathError` |
| SEC-04 | `torch.save` payload with `__reduce__` | `CheckpointIntegrityError`, no execution |
| SEC-05 | Valid tensor `.pt` | Loads with `weights_only=True` |
| SEC-06 | Error text containing `sk-...` / bearer token | Redacted |
| SEC-07 | Loader with checkpoint outside root | `UnsafePathError` |
| SEC-08 | Injected failure in layer 1 during add | Full rollback |
| SEC-09 | Injected failure during remove | `False` + full rollback |
| SEC-10 | bf16 bit flip in base tensor | Fingerprint mismatch |
| SEC-11 | Concurrent buffer writes | No corruption/duplicates |
| SEC-12 | Mock teacher in real mode | `ValueError` unless override |
| SEC-13 | Production teacher failure | Explicit error, no synthetic fallback |
| SEC-14 | Non-measured experiment metrics | `ValidationError` |
| SEC-15 | Duplicate experiment ID | `ValueError` |

## Manual review checklist
- [x] No real secrets in repository.
- [x] No `eval`/`exec`/shell execution in production paths.
- [x] `trust_remote_code=False` defaults.
- [x] `local_files_only=True` defaults.
- [x] Safetensors preferred.
- [x] Error messages wrapped in domain exceptions.
- [x] Telemetry excludes credentials.
- [x] Docs state non-guarantees.

## Tooling
```bash
ruff check dynamic_moe_system benchmarks experiments tests
pip-audit --path /tmp/opencode/dmoe-venv/lib/python3.12/site-packages
grep -RInE "sk-[A-Za-z0-9]{10,}|BEGIN .*PRIVATE KEY|api[_-]?key\s*=" .
```

## Exit criteria
- 0 CRITICAL open.
- 0 HIGH open.
- Security tests pass.
- Any accepted LOW documented in `.factory/SECURITY_AUDIT.md`.
