# Installation — D-MoE 3.0

## Supported environment

- Python 3.10, 3.11 or 3.12
- PyTorch >= 2.2 (CPU or CUDA)
- Linux/macOS/Windows; the reference verification used Linux + CPU
- RAM: 2 GB minimum for the synthetic suite; real MoE checkpoints require model-specific memory

## CPU-only installation

```bash
git clone https://github.com/murdok1982/Autonomous-D-MoE-Architecture-Implementation.git
cd Autonomous-D-MoE-Architecture-Implementation

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

## Optional extras

| Extra | Install | Purpose |
| :--- | :--- | :--- |
| `security` | `pip install -e ".[security]"` | Ed25519 manifest signatures (`cryptography`) |
| `teacher` | `pip install -e ".[teacher]"` | `ProductionTeacher` via OpenAI SDK |
| `gpu` | `pip install -e ".[gpu]"` | `accelerate` for multi-device experiments |
| `experiments` | `pip install -e ".[experiments]"` | Parquet backend (optional) |

## CUDA installation

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -e ".[dev,security,gpu]"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

No CUDA result is claimed by this repository unless `pytest -m gpu tests/gpu` has run on real hardware and the output is recorded.

## Verify

```bash
bash scripts/verify.sh
```

Individual gates:

```bash
ruff check dynamic_moe_system benchmarks experiments tests
pytest tests/ -q
python test_pipeline.py
python -m dynamic_moe_system.distributed.smoke --world-size 2 --output /tmp/dist.json
dmoe sbom --output artifacts/sbom.json
```

Expected reference output: 169 tests pass on CPU (+2 skipped CUDA tests). Distributed smoke requires local TCP sockets and process spawning.

## Troubleshooting

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: torch` | CPU wheel not installed | `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| `Address already in use` | gloo port collision | retry; `free_port()` chooses a local port |
| `Ed25519 signatures require ...` | `cryptography` missing | `pip install -e ".[security]"` |
| Dashboard 503 | snapshot provider failed / missing file | pass an existing snapshot JSON |
| `MemoryPressureError` | expert larger than L1 budget | raise `memory.l1_budget_mb` or shrink expert |
| `ConfigError: Extra inputs are not permitted` | legacy/unknown key | remove it or add a migration; unknown keys are intentionally rejected |
| `blocked: independent_validation_dataset_required` | strict mode without holdout | provide `validation_dataset` or set `require_validation_dataset=False` and accept `UNVERIFIED_NO_HOLDOUT` |
