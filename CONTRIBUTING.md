# Contributing to D-MoE 2.0

## Non-negotiable rules
1. **No fabricated results.** Every metric must come from an executed command.
2. **No mock presented as real.** Mock teachers/responses must carry `provenance="mock"` and `is_synthetic=True`.
3. **No random-weights “real” experiment.** Use `synthetic_mode`.
4. **No test disabled to hide a failure.**
5. **Every bug fix includes a regression test.**
6. **Claims must match validation status** (`dynamic_moe_system/validation.py`).
7. **Structural changes must be atomic** with rollback and postconditions.
8. **New dependency requires justification** in `specs/00-audit/DEPENDENCY_AUDIT.md`.

## Development setup
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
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
     dynamic_moe_system/continual_learning dynamic_moe_system/validation.py \
     dynamic_moe_system/tokenization.py benchmarks --ignore-missing-imports
pytest tests/ -q
```

## Adding a model adapter
1. Declare the architecture in `model_integration/capabilities.py`.
2. Implement load/add/remove/freeze/save in an adapter.
3. Add tests for: load, expansion, inference, persistence round-trip, rollback.
4. Do not mark `validated=True` without evidence paths.

## Adding an experiment
1. Version the dataset (`DatasetBuilder`).
2. Set a seed and record hardware/config.
3. Persist an `ExperimentRecord`; only `metrics_source="measured"`.
4. State the maximum honest `validation_status` and limitations.

## Adding a security-sensitive feature
Update `specs/security/THREAT_MODEL.md`, `SECURITY_TEST_PLAN.md`, and add regression tests.

## Code style
- Ruff + Mypy typed core.
- Prefer domain exceptions over generic `Exception`.
- Use context managers for hooks/locks/temporary resources.
- Never mutate caller-owned dictionaries.

## Reporting issues
Include the exact command, environment, expected vs actual, and whether a real checkpoint/GPU was used.
