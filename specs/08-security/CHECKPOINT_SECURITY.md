# Checkpoint Security — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Path confinement, suffix allow-list, safe deserialization, integrity checks.
- **Implementation:** `dynamic_moe_system/security/paths.py`, `expert_genome/artifacts.py`, `security/provenance.py`
- **Verification:** `pytest tests/security/test_checkpoint_security.py -q`
- **Limitations:** No encryption, no malware scanning, no sandboxing; only structural and path controls.

---

## 1. Threats Addressed

| Threat | Control |
| :--- | :--- |
| Path traversal (`../../etc/passwd`) | `resolve_under_root` |
| Symlink escape | Resolved-path containment check |
| Unsafe file type (`.pkl`, `.bin`, scripts) | Suffix allow-list |
| Arbitrary code execution via pickle | safetensors preferred; `weights_only=True` fallback |
| Corrupt/hostile tensors | finite/non-zero checks, dtype/shape validation |
| Silent artifact tampering | SHA-256 manifest |
| Remote code execution | `trust_remote_code=False`, no auto-download |

## 2. Path Controls

`resolve_under_root(root, untrusted)`:

1. Resolves both root and candidate to absolute paths.
2. Rejects paths outside the root.
3. Rejects symlink escapes after resolution.
4. Returns a `Path`.

`validate_checkpoint_path(path, allowed_roots, suffixes)`:

- resolves under each allowed root;
- checks suffix against `_SAFE_SUFFIXES`;
- rejects non-files;
- returns the path or raises `UnsafePathError`.

Default safe suffixes include safetensors, JSON and specific weight formats. Arbitrary pickle files are not accepted by default.

## 3. Safe Loading

`load_safetensors_file(path)` reads tensors via `safetensors.torch.load_file`.

`safe_torch_load(path, map_location="cpu")` uses `torch.load(..., weights_only=True)`. Plain pickle payloads that require arbitrary classes fail.

**Residual risk:** `weights_only=True` reduces but does not eliminate all deserialization risk; it is a fallback, not the preferred format.

## 4. Integrity

Artifacts store:

- SHA-256 over file bytes;
- byte size;
- tensor count;
- format.

`ExpertArtifactStore.verify()` recomputes the hash before load/promotion. Manifest verification extends this to a set of files and a canonical manifest hash.

## 5. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| Path outside root | `UnsafePathError` |
| Disallowed suffix | `UnsafePathError` |
| Missing file | `FileNotFoundError` |
| Hash mismatch | `CheckpointIntegrityError` / false verification |
| Pickle payload | `safe_torch_load` raises |
| Non-finite tensors | Loader validation error |

## 6. What Is Not Covered

- Malicious but syntactically valid tensors (e.g., backdoored weights).
- Encrypted checkpoints.
- Supply-chain compromise of safetensors/torch.
- Side channels.
- GPU memory attacks.
- Adversarial model behavior.
- Filesystem ACLs or OS-level sandboxing.

## 7. Verification

```bash
pytest tests/security/test_checkpoint_security.py -q
```

Observed tests: traversal, outside-root, disallowed suffix, arbitrary pickle rejection, tensor state acceptance, secret redaction, loader root enforcement.
