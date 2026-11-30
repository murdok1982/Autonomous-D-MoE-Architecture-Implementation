# Reproducibility — D-MoE 3.0

- **Status:** `VERIFIED` for CPU synthetic runs; `BLOCKED` for real-model/GPU/multi-node
- **Scope:** Environment, commands, manifests, seeds, artifacts.
- **Implementation:** `benchmarks/protocol.py`, `results/`, `pyproject.toml`
- **Verification:** Re-run commands below and compare reported values.
- **Limitations:** No container lock, no OS-level pinning, no real-model artifact.

---

## 1. Environment

| Item | Value |
| :--- | :--- |
| OS | Linux x86_64 |
| Python | 3.12.16 |
| torch | 2.15.0+cpu |
| transformers | 5.24.1 |
| pydantic | 2.14.4 |
| CUDA | not available |
| GPU count | 0 |
| RAM | ~16 GB |

## 2. Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Optional extras:

```bash
pip install -e ".[teacher]"      # OpenAI teacher
pip install -e ".[experiments]"  # Parquet
pip install -e ".[gpu]"          # accelerate
pip install -e ".[security]"     # cryptography/Ed25519
```

## 3. Commands

```bash
# Full test suite
pytest tests/ -q

# Zero-downtime demo
python -m experiments.zero_downtime_demo

# Multi-seed protocol
python -m experiments.protocol_demo

# Distributed smoke
python -m dynamic_moe_system.distributed.smoke --world-size 2

# Lint / typing (scoped)
ruff check dynamic_moe_system benchmarks experiments tests
mypy dynamic_moe_system/model_integration dynamic_moe_system/security \
     dynamic_moe_system/persistence dynamic_moe_system/teachers \
     dynamic_moe_system/continual_learning dynamic_moe_system/validation.py \
     dynamic_moe_system/tokenization.py benchmarks --ignore-missing-imports
```

## 4. Recorded Artifacts

| Artifact | Content |
| :--- | :--- |
| `results/zero_downtime_demo.json` | Losses, request count, decision, rollback |
| `results/protocol_demo.json` | Protocol, records, aggregates |
| `results/BENCHMARK_REPORT.md` | Aggregated table and limitations |
| `results/experiments.jsonl` | Immutable experiment records |
| `results/ablation_study.json` | Legacy measured ablation (seed 42) |
| `results/real_moe_experiment.json` | Synthetic-mode experiment artifact |

## 5. Seeds

- Protocol seeds: `42, 43, 44`.
- Demo seeds: `42` (torch manual seed in the demo).
- Test fixtures use fixed seeds where randomness matters.

Changing seeds may change point estimates. Do not compare runs with different seeds without reporting them.

## 6. Manifest

`reproducibility_manifest()` captures:

- git commit;
- command;
- Python/torch versions;
- hardware snapshot;
- seeds;
- dataset hashes;
- environment allow-list;
- model id/mode/checkpoint.

The manifest is embedded in protocol output; it is not cryptographically signed.

## 7. Determinism Boundaries

| Layer | Deterministic? |
| :--- | :--- |
| Config validation | Yes |
| Pure unit tests | Yes |
| Synthetic protocol with fixed seeds | Mostly |
| PyTorch CPU ops | Mostly, not guaranteed across versions |
| CUDA kernels | Not validated |
| Distributed scheduling | Not guaranteed |
| Wall-clock metrics | No |

## 8. Known Reproducibility Risks

1. Transformers major version changes can alter adapters.
2. PyTorch version changes can alter numerical results.
3. `torch.multiprocessing` port selection and scheduling vary.
4. Floating-point reductions may differ by thread count.
5. Results files can be overwritten by reruns.
6. No lockfile pins transitive dependencies.

## 9. What Would Improve Reproducibility

- Pin all dependencies with hashes.
- Provide a container image.
- Store git commit and diff in every result.
- Add a result checksum.
- Separate raw records from aggregates.
- Add a `--no-overwrite` guard for result files.
- Add t-distribution/bootstrap intervals.

## 10. Limitations

- No real-model artifact to reproduce.
- No GPU environment to reproduce.
- No multi-node environment to reproduce.
- No independent reproduction by a third party.
- Synthetic protocol values are not a scientific benchmark.
