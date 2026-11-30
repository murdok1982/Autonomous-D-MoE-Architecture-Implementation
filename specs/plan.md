# D-MoE 2.0 — Implementation Plan

## Objective
Turn a synthetic prototype into a verifiable, modular dynamic-MoE system with honest scientific status.

## Constraints
- No destructive git operations.
- No fabricated results.
- CPU-only environment; no external pretrained checkpoints.
- Preserve valid existing functionality.

## Phases

| Phase | Scope | Status | Exit evidence |
| :--- | :--- | :--- | :--- |
| P0 | Audit and critical corrections | Complete | `specs/00-audit/*`, 98 tests |
| P1 | Packaging, CI, config | Complete | `pyproject.toml`, CI YAML, ruff/mypy |
| P2 | Model integration modes | Complete | loader tests, synthetic experiment |
| P3 | Neurogenesis | Complete | analyzer/factory tests |
| P4 | Continual learning | Complete | EWC/replay/distillation/forgetting tests |
| P5 | Adaptive routing | Complete | routing tests + orchestrator wiring |
| P6 | Expert lifecycle | Complete | state machine + recovery tests |
| P7 | Consolidation safety | Complete | validated merge/rollback tests |
| P8 | Benchmark engine | Complete | registry + measured ablation |
| P9 | Hardware adaptation | Complete | CPU planner tests |
| P10 | Security & release docs | Complete | security suite, reports |

## Non-goals
- Multi-GPU billion-parameter training.
- Claiming `PRODUCTION_READY`.
- Downloading external checkpoints automatically.
- Human/linguistic quality evaluation.

## Reproduction Order
1. `pip install -e ".[dev]"`
2. `ruff check dynamic_moe_system benchmarks experiments tests`
3. `mypy <typed core> --ignore-missing-imports`
4. `pytest tests/ -q`
5. `python test_pipeline.py`
6. `python -m experiments.experiment_real_moe --mode synthetic --limit 6`
7. `python -m experiments.ablation_study --seeds 1 --limit 4`
8. `python -m benchmarks.run --model mock_moe --limit 4`
