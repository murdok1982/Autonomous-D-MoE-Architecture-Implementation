# KNOWN ISSUES

## Scientific / validation
1. **No real pre-trained checkpoint evaluated.** Real mode is implemented and tested with saved fixtures, not a public production model. Status capped at `REAL_MODEL_VALIDATED` in principle, but the recorded results are `SYNTHETICALLY_VALIDATED`.
2. **Synthetic datasets.** The 500+ samples/domain are templated `synthetic_generated` data. They validate splits/pipelines, not generalisation.
3. **Single seed** in recorded results. Multi-seed support exists but was not run for the published JSON.
4. **No human evaluation.**
5. **No GPU execution.** CUDA planning is implemented, but not benchmarked on hardware.
6. **Negative synthetic gains.** Expert addition did not improve specialized loss on the tiny synthetic model. This is reported, not hidden.

## Engineering
7. **EWC/replay not auto-applied** by `AutonomousTrainer` (TD-02). Components are tested but integration is experimental.
8. **Fused base protection** uses masked gradients + zero weight decay + integrity gate, not physically separate per-expert parameters.
9. **Consolidation uses weight interpolation**, not task-vector arithmetic.
10. **`torch.compile` compatibility** of in-place tensor resizing is untested.
11. **Activation memory estimator** is conservative/heuristic.
12. **CI confidence intervals** use normal approximation, not t-distribution.
13. **Fused router class** is architecture-native; `DynamicRouterGate` applies to modular adapters.
14. **No Parquet backend**; JSONL is the supported format.
15. **No OS sandbox**; security guarantees are library-level, not process isolation.

## Documentation
16. Legacy Spanish module docstrings coexist with English technical docs.
17. Some historical files (`AUDIT.md`) remain for traceability; the authoritative audit is `specs/00-audit/`.

## Accepted risks
- See `specs/00-audit/RISK_REGISTER.md` R-09, R-11, R-16.
