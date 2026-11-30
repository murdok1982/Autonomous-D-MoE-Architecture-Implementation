# BASELINE TEST REPORT

- **Date:** 2026-11-30
- **Baseline commit:** `f2800fa`
- **Environment:** Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 5.24.1, Linux x86_64, no CUDA.

---

## 1. Initial Condition

The repository had **no Deep Learning stack installed** in the audit environment. A reproducible Python 3.12 virtual environment was created in `/tmp/opencode/dmoe-venv` with:

```bash
uv venv --python 3.12 /tmp/opencode/dmoe-venv
uv pip install --python /tmp/opencode/dmoe-venv/bin/python \
  --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python /tmp/opencode/dmoe-venv/bin/python \
  "transformers>=4.44" safetensors pydantic psutil pytest pytest-cov ruff mypy numpy
```

## 2. Initial Failure Discovered

The first baseline collection failed:

```text
NameError: name 'Any' is not defined
dynamic_moe_system/test_pipeline.py:117
```

The module used `Any` in annotations without importing it. It only “worked” under Python 3.14's lazy annotation semantics; Python 3.12 evaluates annotations eagerly. This was fixed by importing `Any, Dict, List, Optional, Tuple`.

## 3. Baseline After Minimal Fix

```text
$ pytest tests/ -q
17 passed in 5.90s

$ python test_pipeline.py
TODOS LOS INVARIANTES Y TESTS HAN SIDO SUPERADOS SATISFACTORIAMENTE
```

Important: the baseline tests validated *synthetic wiring*, not real-model science. The old reports nevertheless claimed certification. See `REPOSITORY_AUDIT.md` C-01..C-04.

## 4. Final Suite

```text
$ pytest tests/ -q
98 passed in 6.8s
```

Breakdown:

| Suite | Tests | Purpose |
| :--- | ---: | :--- |
| `tests/unit/` | 46 | P0 corrections, continual learning, routing, lifecycle, consolidation, execution, datasets, integrity. |
| `tests/integration/` | 3 | Router persistence, adapter capabilities, Qwen round-trip. |
| `tests/scientific/` | 5 | Measured ablation, immutable experiment registry. |
| `tests/security/` | 7 | Path traversal, safe deserialization, secret redaction. |
| Legacy `tests/test_*.py` | 19 | Regression protection for original invariants. |
| Root `test_pipeline.py` | 6 scenarios | Structural expansion, isolation, router loss, pruning, merging, closed loop. |

## 5. Commands Executed

```bash
pytest tests/ -q
python test_pipeline.py
python -m experiments.experiment_real_moe --mode synthetic --limit 6
python -m experiments.ablation_study --seeds 1 --limit 4
python -m benchmarks.run --model mock_moe --limit 4
ruff check dynamic_moe_system benchmarks experiments tests
mypy dynamic_moe_system/model_integration dynamic_moe_system/security \
     dynamic_moe_system/persistence dynamic_moe_system/teachers \
     dynamic_moe_system/continual_learning dynamic_moe_system/validation.py \
     dynamic_moe_system/tokenization.py benchmarks --ignore-missing-imports
```

## 6. What the Baseline Did Not Prove

- No pre-trained checkpoint was loaded.
- No real corpus was used.
- No GPU was available.
- Mock teacher responses were used for synthetic runs.
- Five-item benchmarks could not support generalisation claims.

These gaps are recorded in every final report and limit the maximum validation status to `SYNTHETICALLY_VALIDATED`.
