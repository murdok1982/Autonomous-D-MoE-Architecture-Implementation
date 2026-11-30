# Security Policy — D-MoE 3.0

## Supported scope

D-MoE is a local research library/CLI plus an optional read-only dashboard. It loads model checkpoints, datasets, artifact manifests and optional external teacher responses. It is **not** a multi-tenant service and has no built-in authentication layer.

## Reporting a vulnerability

Do not open a public issue for an exploitable vulnerability. Contact the maintainers privately with:

- affected version/commit,
- exact reproduction command,
- impact,
- suggested mitigation.

## Security guarantees implemented

- Path traversal and paths outside configured roots are rejected (`security/paths.py`).
- Single-file checkpoints must use an allow-listed suffix; safetensors is preferred.
- `torch.load` is restricted to `weights_only=True`; `trust_remote_code=False` and `local_files_only=True` by default.
- Teacher credentials are read from environment/injection and redacted before logging.
- Exact SHA-256 fingerprints over parameter names/shapes/dtypes/bytes.
- Artifact manifests with per-file SHA-256, size and canonical manifest hash.
- Optional Ed25519 signatures; unsigned manifests are labelled `unsigned`, never authentic.
- Model registry approval requires manifest verification, tests and zero CRITICAL/HIGH findings; promotion requires approval.
- Secret scanner + CycloneDX-style SBOM generator (`dmoe sbom`).
- Genome/registry/experiment writes use atomic replace; experiment IDs are immutable.
- Dashboard: GET-only, CSP, `X-Frame-Options: DENY`, `nosniff`, no data-driven `innerHTML`, localhost bind by default.
- Runtime promotion verifies candidate fingerprints; active model is not mutated in place.
- Agent proposals cannot promote, delete data, disable security or alter evaluation criteria.

## Non-guarantees / limitations

- No OS-level sandbox, container isolation or HSM/key management.
- No independent third-party penetration test in this branch; see `SECURITY_AUDIT.md`.
- No protection against a compromised local Python environment or malicious dependency at install time.
- A manifest proves integrity and (when signed) authorship under a trust root; it does not prove the model is safe or semantically correct.
- No GPU, live vLLM, multi-node or real-teacher security testing.
- Dashboard is unauthenticated; do not expose it publicly without a reverse proxy with auth/TLS.
- JSON registries are single-writer; concurrent multi-process writers are not supported beyond atomic replace.

## Safe usage

```bash
pip install -e ".[dev,security]"
export DMOE_CHECKPOINT_ROOT=./checkpoints
```

```python
from dynamic_moe_system.model_integration import load_model, ModelMode

loaded = load_model(
    ModelMode.REAL,
    model_id_or_path="./checkpoints/my-model",
    allowed_roots=["./checkpoints"],
)
```

```python
from dynamic_moe_system.security import build_manifest, verify_manifest, write_manifest

manifest = build_manifest("./model", ["config.json", "model.safetensors"], model_id="my-moe")
write_manifest(manifest, "./model")
assert verify_manifest("./model").ok
```

## Secret handling

- Never commit `.env` or keys.
- `OPENAI_API_KEY` is read at runtime only.
- Telemetry/logging redacts `sk-...`, `api_key=...` and bearer tokens.
- Security tests use fake key-shaped fixtures; the scanner allow-lists `tests/`.
- Run `dmoe sbom --output artifacts/sbom.json` before release; it fails on detected secrets.

## Dependency hygiene

```bash
pip-audit --path .venv/lib/python*/site-packages
pip install -e ".[dev,security]"
```

`cryptography` is optional and only needed for Ed25519 signatures. See `specs/00-audit/DEPENDENCY_AUDIT.md` and `SECURITY_AUDIT.md`.
