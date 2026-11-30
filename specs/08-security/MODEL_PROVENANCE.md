# Model Provenance — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Artifact manifests, SHA-256, optional Ed25519 signatures, model registry approvals.
- **Implementation:** `dynamic_moe_system/security/provenance.py`, `security/model_registry.py`
- **Verification:** `pytest tests/security/test_provenance_registry.py -q`
- **Limitations:** Signatures are optional in the artifact layer, but `ModelRegistry` defaults to requiring a valid signature for approval/promotion. Unsigned artifacts are integrity-only and explicitly non-authentic. No PKI, revocation or transparency log.

---

## 1. Manifest

`ArtifactManifest`:

| Field | Meaning |
| :--- | :--- |
| `schema_version` | 1 |
| `manifest_id` | Hash-derived id |
| `created_at` | UTC |
| `model_id` | Model identity |
| `revision` | Optional revision |
| `files` | `ArtifactFile(path, sha256, bytes)` |
| `metadata` | Free-form but typed dict |
| `manifest_hash` | SHA-256 of canonical JSON |
| `signature_algorithm` | `none` or `ed25519` |
| `signer` | Optional |
| `signature` | Optional base64 |

Canonical JSON excludes `signature` and `manifest_hash` to avoid self-reference.

## 2. Verification

`verify_manifest(root, public_key_b64=None)` returns:

- `ok`
- `manifest_hash_ok`
- `files_ok`
- `signature_status`: `unsigned`, `valid`, `invalid`, `not_checked`
- `errors`
- `verified_files`

A manifest can be integrity-valid but unsigned. `verify_manifest().ok` is `False` unless the caller explicitly sets `allow_unsigned=True`; the artifact is never labelled authentic.

## 3. Signatures

- `generate_keypair()` returns base64 private/public keys.
- `sign_manifest()` signs the canonical manifest hash.
- `verify_signature()` checks with Ed25519.
- Requires the optional `cryptography` extra.

**Failure:** missing dependency raises; no fallback to a fake signature.

## 4. Model Registry

`ModelRegistry` persists model records with:

- checkpoint path and fingerprint;
- manifest hash and config hash;
- dataset ids and training metadata;
- evaluations;
- `manifest_verified`, `signature_verified`;
- status: `CANDIDATE`, `APPROVED`, `ACTIVE`, `DEGRADED`, `ARCHIVED`, `ROLLED_BACK`;
- approvals and deployment history.

`approve()` requires:

- manifest verification (unless explicitly disabled);
- unit and integration tests;
- zero critical/high security findings;
- non-empty evidence.

`promote()` requires a successful approval, integrity verification and (by default) a valid signature. `rollback()` restores the recorded `previous_version`, rejects `REJECTED`/`QUARANTINED` targets and re-verifies integrity/signature.

## 5. Security Properties

| Property | Status |
| :--- | :--- |
| Tampering detectable | Yes (SHA-256) |
| Signature optional and explicit | Yes |
| Unsigned distinguished from valid | Yes |
| Approval requires evidence | Yes |
| Promotion requires approval | Yes |
| Deployment history recorded | Yes |
| Key revocation | No |
| Timestamp authority | No |

## 6. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| File hash mismatch | `files_ok=False` |
| Manifest hash mismatch | `manifest_hash_ok=False` |
| Invalid signature | `signature_status=invalid` |
| Missing manifest | Approval fails |
| Missing tests | Approval fails |
| Security findings | Approval fails |
| Promote unapproved | `RegistryError` |

## 7. Limitations

- No PKI, certificate chain or key rotation.
- No revocation list.
- No transparency log or external timestamp.
- Unsigned artifacts are permitted by default.
- `ModelRegistry` has no cross-process lock.
- Signature covers the manifest, not the live model's runtime behavior.
- No SBOM-to-manifest binding.

## 8. Verification

```bash
pytest tests/security/test_provenance_registry.py -q
```

Observed: tamper detection, signed vs unsigned separation, approval requires manifest/tests/signature policy, security findings rejected, rollback cannot reactivate a rejected version. See `tests/security/test_provenance_registry.py`.
