#!/usr/bin/env bash
# Run the full local verification gate.
set -euo pipefail

PYTHON="${PYTHON:-python}"

echo "[1/6] Ruff"
ruff check dynamic_moe_system benchmarks experiments tests

echo "[2/6] Mypy (typed core)"
mypy dynamic_moe_system/model_integration \
     dynamic_moe_system/security \
     dynamic_moe_system/persistence \
     dynamic_moe_system/teachers \
     dynamic_moe_system/continual_learning \
     dynamic_moe_system/validation.py \
     dynamic_moe_system/tokenization.py \
     benchmarks --ignore-missing-imports

echo "[3/6] Pytest"
"$PYTHON" -m pytest tests/ -q

echo "[4/6] Root pipeline"
"$PYTHON" test_pipeline.py

echo "[5/6] Synthetic experiment"
"$PYTHON" -m experiments.experiment_real_moe --mode synthetic --limit 4

echo "[6/6] Measured ablation (single seed, small slice)"
"$PYTHON" -m experiments.ablation_study --seeds 1 --limit 4

echo "All gates passed."
