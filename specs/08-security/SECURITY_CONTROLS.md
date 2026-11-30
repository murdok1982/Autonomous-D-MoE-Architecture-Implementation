# Security Controls — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED` (controls), `NOT_AUDITED` (independent review)
- **Scope:** Control catalog, enforcement points, residual risk.
- **Implementation:** `security/`, `core/policies.py`, `dashboard/server.py`, `runtime/backends.py`
- **Verification:** `pytest tests/security -q`; `pytest tests/unit/test_backends_security.py -q`
- **Limitations:** No independent penetration test, no production hardening, no multi-tenant auth.

---

## 1. Control Catalog

| ID | Control | Enforcement | Test |
| :--- | :--- | :--- | :--- |
| SC-01 | Strict config schema | Pydantic `extra=forbid` | `test_config_strict.py` |
| SC-02 | Root-confined paths | `resolve_under_root` | `test_checkpoint_security.py` |
| SC-03 | Suffix allow-list | `validate_checkpoint_path` | same |
| SC-04 | Safe deserialization | safetensors / `weights_only=True` | same |
| SC-05 | Artifact hashing | SHA-256 per file | `test_expert_genome.py` |
| SC-06 | Manifest verification | canonical hash + files | `test_provenance_registry.py` |
| SC-07 | Optional signatures | Ed25519 | same |
| SC-08 | Approval evidence | registry approve | same |
| SC-09 | Security gate on promotion | `PromotionPolicy` | `test_zero_downtime_runtime.py` |
| SC-10 | Secret redaction | `redact_secrets` | `test_checkpoint_security.py` |
| SC-11 | Secret scan | `scan_secrets` | `test_backends_security.py` |
| SC-12 | SBOM | `generate_sbom` | same |
| SC-13 | Dashboard read-only | POST → 405 | `test_observability_dashboard.py` |
| SC-14 | Dashboard CSP/headers | `_SECURITY_HEADERS` | same |
| SC-15 | Static path confinement | `Dashboard._static` | same |
| SC-16 | Backend capability refusal | `assert_operation_supported` | `test_backends_security.py` |
| SC-17 | No fake vLLM | `VLLMControlPlane` | same |
| SC-18 | Audit chain | `EventBus.verify_chain` | **no dedicated test** |
| SC-19 | Governance blocks mutations | `GovernanceAgent` | `test_intelligence.py` |
| SC-20 | Human authorization for high risk | proposal status | same |

## 2. Enforcement Boundaries

```text
Untrusted input
  ├─ config JSON        -> strict Pydantic validation
  ├─ checkpoint path    -> root + suffix + resolved containment
  ├─ checkpoint bytes   -> safetensors / weights_only
  ├─ artifact files     -> SHA-256 manifest
  ├─ dataset rows       -> schema + split/leakage checks
  ├─ HTTP dashboard     -> GET only + CSP + path confinement
  └─ research proposal  -> governance forbidden-key checks
```

## 3. Authentication and Authorization

There is **no authentication or authorization**. The system assumes a single trusted local operator. The dashboard binds to `127.0.0.1` by default. This is explicitly out of scope for the current threat model.

## 4. Secrets

- Teacher API keys are read from environment, not stored in config.
- Logs redact common key/token patterns.
- Scanner detects patterns in text files and supports allow-listing.
- No secret manager integration.

## 5. Supply Chain

- `generate_sbom()` inventories installed distributions.
- `pip-audit` is recommended but not part of the test suite.
- No lockfile with hashes.
- No signature verification of PyPI packages.
- Optional dependencies are isolated.

## 6. Residual Risks

| Risk | Severity | Residual |
| :--- | :--- | :--- |
| Malicious weights that pass hash checks | High | Accepted: provenance ≠ safety |
| Unsigned artifacts accepted | Medium | Integrity-only; `ModelRegistry` requires a valid signature by default. Explicit `allow_unsigned` is development-only. |
| No auth on dashboard | Medium | Localhost default; accepted |
| Event tail truncation undetectable | Medium | Accepted: no external anchor |
| Registry multi-process race | Medium | Accepted: single operator assumption |
| GPU memory attacks | High | Out of scope / blocked |
| vLLM engine vulnerabilities | High | Out of scope / blocked |
| Supply-chain compromise | High | Partially mitigated by SBOM |
| No independent audit | High | Open |

## 7. Security Testing Gaps

- No fuzzing of config/paths/manifests.
- No fault injection on registry/event writes.
- No dependency CVE scan in CI.
- No TLS/auth tests.
- No GPU/vLLM security tests.
- No multi-process race tests.

## 8. Release Position

**Not production-approved.** `SECURITY_AUDIT.md` in `.factory/` must be consulted; this specification does not override it. A production claim would require an independent audit, threat-model review, auth design and operational hardening.

## 9. Verification

```bash
pytest tests/security tests/unit/test_backends_security.py tests/unit/test_observability_dashboard.py -q
```
