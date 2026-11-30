# Security Policy — D-MoE 2.0

## Supported scope
D-MoE is a local research library/CLI. It loads model checkpoints, datasets and optional external teacher responses. It is **not** a multi-tenant service.

## Reporting a vulnerability
Do not open a public issue for an exploitable vulnerability. Contact the maintainers privately with:
- affected version/commit,
- exact reproduction command,
- impact,
- suggested mitigation.

## Security guarantees implemented
- Path traversal and paths outside configured roots are rejected.
- Single-file checkpoints must use an allow-listed suffix.
- Safetensors is preferred; `torch.load` is restricted to `weights_only=True`.
- `trust_remote_code=False` and `local_files_only=True` by default.
- Teacher credentials are read from environment or injected; error messages are redacted.
- Checkpoints, dataset manifests and experiment registries are written atomically.
- Experiment metrics are immutable and measured-only.

## Non-guarantees / limitations
- No OS-level sandbox or container isolation.
- No independent penetration test.
- No protection against a compromised local Python environment.
- No claim that a checkpoint labelled “pretrained” is semantically trustworthy; provenance is recorded, not verified against an external registry.
- No GPU security testing.

## Safe usage
```bash
# Pin dependencies
pip install -e ".[dev]"

# Keep checkpoints inside an allowed root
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

## Secret handling
- Never commit `.env` or keys.
- `OPENAI_API_KEY` is read at runtime only.
- Telemetry uses redaction for `sk-...`, `api_key=...` and bearer tokens.
- Test fixtures contain fake key-shaped strings solely to verify redaction.

## Dependency hygiene
Run before release:
```bash
pip-audit --path .venv/lib/python*/site-packages
```
See `specs/00-audit/DEPENDENCY_AUDIT.md` for the last recorded result.
