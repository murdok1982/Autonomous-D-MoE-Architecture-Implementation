# Contributing to D-MoE 3.0

## Non-negotiable rules

1. **No fabricated results.** Every metric comes from an executed command.
2. **No mock/simulation presented as real.** Label `SYNTHETIC`, `SIMULATED`, `ESTIMATED`, `MEASURED`, `VERIFIED`.
3. **No random-weights “real” experiment.** Use `synthetic_mode`.
4. **No test disabled to hide a failure.**
5. **Every bug fix includes a regression test.**
6. **Claims must match validation status** (`dynamic_moe_system/validation.py`).
7. **Structural changes must be atomic/reversible** with rollback and postconditions.
8. **No promotion without policy evidence.** Agents propose; policies decide.
9. **New dependency requires justification** in `specs/00-audit/DEPENDENCY_AUDIT.md`.

## Development setup

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,security]"
```

## Before opening a PR

```bash
bash scripts/verify.sh
```

Manual gates:

```bash
ruff check dynamic_moe_system benchmarks experiments tests
mypy dynamic_moe_system/model_integration dynamic_moe_system/security \
     dynamic_moe_system/persistence dynamic_moe_system/teachers \
     dynamic_moe_system/continual_learning dynamic_moe_system/expert_genome \
     dynamic_moe_system/evolution dynamic_moe_system/runtime \
     dynamic_moe_system/observability dynamic_moe_system/validation.py \
     dynamic_moe_system/tokenization.py benchmarks --ignore-missing-imports
pytest tests/ -q
python test_pipeline.py
```

## Adding a model adapter

1. Declare the architecture in `model_integration/capabilities.py`.
2. Implement load/add/remove/freeze/save in an adapter.
3. Add tests for load, expansion, inference, persistence round-trip and rollback.
4. Do not mark `validated=True` without evidence paths.
5. Run `discover_moe_capabilities(model)` and record actual structure.

## Adding an evolution operation

1. Snapshot structure/tensors before mutation.
2. Emit an audit event.
3. Require measured evidence and a policy gate.
4. Implement exact rollback or documented functional restore.
5. Add unit tests for rejection, success and rollback.

## Adding a routing strategy

1. Return normalised `RoutingDecision` weights.
2. Add metrics (entropy, confidence, imbalance, utilization).
3. Add a comparator test and health/fallback test.
4. Document calibration; no universal constants.

## Adding a continual-learning technique

1. Add a config switch.
2. Define the loss term and interaction with EWC/replay.
3. Add a trainer integration test and an ablation entry.
4. Do not claim forgetting is solved.

## Adding an experiment

1. Version the dataset (`DatasetBuilder`).
2. Set seeds and record hardware/config/code version.
3. Persist an `ExperimentRecord`; only `metrics_source="measured"`.
4. State the maximum honest `validation_status` and limitations.
5. Preserve negative results.

## Adding a security-sensitive feature

Update `specs/security/THREAT_MODEL.md`, `SECURITY.md`, and add regression tests. Security tests must cover traversal, deserialization, headers and auth boundaries where applicable.

## Code style

- Python 3.10+, Ruff + Mypy typed core.
- Domain exceptions over generic `Exception`.
- Context managers for hooks/locks/temporary resources.
- Never mutate caller-owned dictionaries.
- No `innerHTML` with snapshot data in the dashboard.
- No secrets or large artifacts in git.

## Reporting issues

Include the exact command, environment, expected vs actual, and whether a real checkpoint/GPU was used.
