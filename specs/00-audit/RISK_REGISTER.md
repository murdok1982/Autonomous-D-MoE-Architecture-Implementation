# RISK REGISTER

| ID | Risk | Likelihood | Impact | Severity | Mitigation | Residual |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R-01 | A synthetic run is mistaken for a real-model result. | Medium | Critical | Critical | Explicit mode enum, provenance, validation-state gate, report labels. | Low |
| R-02 | Mock teacher output enters a production report. | Medium | High | High | Separate classes, provenance fields, real-model mode rejects mock unless explicitly overridden. | Low |
| R-03 | Partial expert surgery corrupts a checkpoint. | Low | High | High | Atomic multi-layer transactions + rollback tests. | Low |
| R-04 | Base weights drift silently. | Low | High | High | Exact byte fingerprint over structural base slices, verified before commit. | Low |
| R-05 | Malicious checkpoint executes code. | Low | Critical | Critical | Safetensors preference, `weights_only=True`, remote code disabled, path allow-list. | Low |
| R-06 | Token-mask bug inflates model quality. | Medium | High | High | Single-pass tokenization, offsets/suffix fallback, token-weighted loss tests. | Low |
| R-07 | Router collapses to one expert after expansion. | Medium | Medium | Medium | Entropy metrics, calibration, confidence gate, load-balance diagnostics. | Medium |
| R-08 | A rare but critical domain expert is pruned. | Medium | High | High | Frequency + utility agreement, protected set, validation-gain inputs. | Low |
| R-09 | EWC/replay integration is not used by default trainer, so forgetting is not automatically mitigated. | High | Medium | High | Components implemented/tested; documented as experimental; trainer integration listed as TD-02. | Medium |
| R-10 | Fused shared tensors receive weight decay and drift despite hooks. | Low | High | High | Shared tensors marked `_dmo_partial_trainable`; optimizer sets weight decay 0; integrity gate catches drift. | Low |
| R-11 | Evaluation on synthetic data is over-interpreted. | High | High | High | `SYNTHETICALLY_VALIDATED` max status, limitations in every report. | Medium |
| R-12 | Hardware assumptions break CPU-only environments. | Low | Medium | Medium | CPU planner/tests; no unconditional CUDA calls. | Low |
| R-13 | Concurrent buffer writers corrupt JSONL. | Low | Medium | Medium | Process lock + file lock + atomic replace. | Low |
| R-14 | Dependency drift (Transformers major version) breaks adapters. | Medium | Medium | Medium | Version range `<6`, capability registry, integration tests. | Medium |
| R-15 | Experiment metrics edited manually. | Low | Medium | Medium | Registry rejects duplicate IDs, only measured metrics accepted; no mutation API. | Low |
| R-16 | No human/scientific review. | High | High | High | Explicitly out of scope; `PRODUCTION_READY` not claimed. | Accepted |
