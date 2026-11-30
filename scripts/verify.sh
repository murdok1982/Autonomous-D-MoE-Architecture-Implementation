#!/usr/bin/env bash
# Run the full local D-MoE 3.0 verification gate.
set -euo pipefail

PYTHON="${PYTHON:-python}"

echo "[1/9] Ruff"
ruff check dynamic_moe_system benchmarks experiments tests

echo "[2/9] Mypy (typed core)"
mypy dynamic_moe_system/model_integration \
     dynamic_moe_system/security \
     dynamic_moe_system/persistence \
     dynamic_moe_system/teachers \
     dynamic_moe_system/continual_learning \
     dynamic_moe_system/expert_genome \
     dynamic_moe_system/evolution \
     dynamic_moe_system/runtime \
     dynamic_moe_system/observability \
     dynamic_moe_system/validation.py \
     dynamic_moe_system/tokenization.py \
     benchmarks --ignore-missing-imports

echo "[3/9] Pytest"
"$PYTHON" -m pytest tests/ -q

echo "[4/9] Root pipeline"
"$PYTHON" test_pipeline.py

echo "[5/9] Synthetic closed-loop experiment"
"$PYTHON" -m experiments.experiment_real_moe --mode synthetic --limit 4

echo "[6/9] Zero-downtime demonstration"
"$PYTHON" -m experiments.zero_downtime_demo --output results/zero_downtime_demo.json

echo "[7/9] Multi-seed measured protocol (3 seeds, small slice)"
"$PYTHON" -m experiments.protocol_demo --seeds 3 --output results/protocol_demo.json

echo "[8/9] Distributed gloo smoke (2 real processes)"
"$PYTHON" -m dynamic_moe_system.distributed.smoke --world-size 2 --output results/distributed_smoke.json

echo "[9/9] Supply-chain scan"
mkdir -p artifacts
"$PYTHON" - <<'PY'
from dynamic_moe_system.security.scanner import generate_sbom, scan_secrets
sbom = generate_sbom("artifacts/sbom.json")
findings = scan_secrets(".")
print(f"SBOM components: {len(sbom['components'])}")
if findings:
    for finding in findings:
        print(finding.to_dict())
    raise SystemExit("Secret findings detected")
print("No secret findings")
PY

echo "All gates passed."
