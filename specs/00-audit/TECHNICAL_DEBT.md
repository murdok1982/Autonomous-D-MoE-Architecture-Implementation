# TECHNICAL DEBT REGISTER

| ID | Debt | Area | Impact | Status | Follow-up |
| :--- | :--- | :--- | :--- | :--- | :--- |
| TD-01 | Legacy modules (`telemetry_and_buffer`, `autonomous_trainer`) use broad `dict[str, Any]` rather than fully typed domain models. | Core | Medium | Partial | Introduce typed protocols for model outputs and batch payloads. |
| TD-02 | `AutonomousTrainer` does not yet consume the full `ContinualLearningEngine` (EWC/replay/distillation) automatically. | Continual learning | Medium | Open | Add an opt-in `continual_engine` to the trainer with measured forgetting gates. |
| TD-03 | Consolidation `merge_two_experts` uses simple interpolation, not task-vector arithmetic. | Consolidation | Low | Documented | Rename/document as interpolation; task vectors require a base-reference delta. |
| TD-04 | Fused adapters use gradient hooks + zero weight decay for shared tensors rather than physically separate parameters. | Adapters | Medium | Documented | Evaluate per-expert parameter splitting with fused forward compatibility. |
| TD-05 | `torch.compile` compatibility with in-place tensor resizing is not tested. | Performance | Medium | Open | Add compile-specific smoke tests on supported torch versions. |
| TD-06 | Tiny RAM/VRAM activation estimate (64 bytes/token-equivalent) is conservative, not model-specific. | Execution | Low | Documented | Replace with measured activation profiling. |
| TD-07 | Statistical CI uses normal approximation, not a t-distribution. | Benchmark | Low | Documented | Use SciPy/t-distribution when available; keep dependency optional. |
| TD-08 | Synthetic datasets are templated and low diversity. | Data | Medium | Documented | Add real JSONL corpora and versioned manifests; do not use templates for generalisation claims. |
| TD-09 | Experiment registry is JSONL; no Parquet backend. | Benchmark | Low | Optional | Add Parquet writer behind `experiments` extra. |
| TD-10 | No GPU CI runner. | Infrastructure | Medium | Open | Add a self-hosted/GPU workflow with smoke tests and VRAM planning. |
| TD-11 | `ProductionTeacher` structured-output compatibility depends on the installed OpenAI SDK. | Teacher | Low | Tested with fake client | Add contract tests against the pinned SDK version. |
| TD-12 | Legacy Spanish module docstrings coexist with English technical docs. | Docs | Low | Accepted | Normalize module docstrings gradually. |
