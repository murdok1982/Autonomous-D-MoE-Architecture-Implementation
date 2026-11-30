# DEPENDENCY AUDIT

- **Date:** 2026-11-30
- **Canonical manifest:** `pyproject.toml`
- **Audit environment:** `/tmp/opencode/dmoe-venv` (Python 3.12.16)

---

## 1. Runtime Dependencies

| Package | Constraint | Purpose | Alternative / Notes |
| :--- | :--- | :--- | :--- |
| `torch` | `>=2.2` | Tensors, autograd, CPU/CUDA execution. | Non-negotiable core. CPU wheel documented for CI. |
| `transformers` | `>=4.44,<6` | Qwen2-MoE / Mixtral adapters and checkpoint I/O. | Upper bound prevents untested major API breakage. |
| `pydantic` | `>=2.6,<3` | Strict schemas. | v2 required for `model_validator`/`model_post_init`. |
| `psutil` | `>=5.9` | RAM/VRAM profile. | Could be removed with `/proc` parsing, not worth it. |
| `safetensors` | `>=0.4` | Code-free weights. | Security requirement. |
| `numpy` | `>=1.24` | Byte views during hashing. | Torch-only alternative possible; kept for compatibility. |

## 2. Optional Extras

| Extra | Package | Purpose | Why optional |
| :--- | :--- | :--- | :--- |
| `dev` | pytest, pytest-cov, ruff, mypy, pip-audit | Quality/security gates | Not needed at runtime. |
| `teacher` | openai | `ProductionTeacher` | Mock/synthetic runs must not require network SDK. |
| `experiments` | pyarrow | Future Parquet export | JSONL is sufficient for current engine. |
| `gpu` | accelerate | Multi-device execution | CPU path fully supported without it. |
| `security` | cryptography | Ed25519 manifest signatures | Unsigned artifacts are integrity-only; no PKI/HSM. |

## 3. Removed / Avoided Dependencies

- **MLflow:** not introduced; the custom immutable JSONL registry covers current needs with fewer moving parts.
- **PEFT/TRL:** not introduced because no LoRA/RL experiment is implemented; adding them would be unused weight.
- **Docker:** optional and not required for the tested CPU workflow.

## 4. Automated Audit

Command:

```bash
PIPAPI_PYTHON_LOCATION=/tmp/opencode/dmoe-venv/bin/python pip-audit --progress-spinner off
```

Executed result (venv path restricted):

```text
$ PIPAPI_PYTHON_LOCATION=/tmp/opencode/dmoe-venv/bin/python pip-audit --progress-spinner off
No known vulnerabilities found

Name  Skip Reason
torch Dependency not found on PyPI and could not be audited: torch (2.15.0+cpu)
```

- `setuptools` was upgraded from `78.1.0` to `84.2.1` after a first audit reported build-tool advisories; the final restricted audit is clean.
- `torch==2.15.0+cpu` is a local wheel variant and cannot be matched against PyPI advisories by this tool. CI uses the official CPU index; the release process must re-run `pip-audit` against the exact production wheel.
- No runtime dependency advisory remains in the audited environment.

## 5. Supply-Chain Controls

- `trust_remote_code=False` by default.
- `local_files_only=True` by default.
- Checkpoint suffix allow-list and allowed roots.
- Safetensors preferred; `torch.load(weights_only=True)` only.
- No post-install scripts or model downloads in CI.
- `dmoe sbom` generates a CycloneDX 1.5 SBOM; CI fails on secret-scan findings.
- Dependabot is configured for pip and GitHub Actions.
