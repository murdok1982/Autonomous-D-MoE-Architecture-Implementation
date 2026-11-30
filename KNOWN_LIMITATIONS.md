# Known Limitations — D-MoE 3.0

This file is part of the deliverable. A limitation is not hidden because a feature exists.

## 1. Model and data

1. **No real pre-trained MoE checkpoint was evaluated.** Real mode is implemented and tested with fixtures, but no public production checkpoint was available offline and no large download was authorized.
2. **Synthetic data dominates.** The 500-sample templated corpora validate splits, leakage controls and pipelines; they do not prove generalization.
3. **No human or LLM-as-judge evaluation.**
4. **No multilingual or domain-quality study.**
5. **Tokenizer coverage is not validated for production checkpoints.**

## 2. Hardware and backends

6. **No GPU was available.** CUDA planning exists; `tests/gpu` is prepared but was not run here.
7. **No live vLLM engine.** `runtime/vllm_adapter.py` is capability-gated and raises when unavailable; no engine is simulated.
8. **No multi-node or expert-parallel execution.** Only a real 2-process gloo smoke, sharded checkpoints and a placement planner are verified.
9. **`torch.compile` and CUDA Graphs are not supported for hot-swap.** Recompilation/capture invalidation is documented; no claim is made.
10. **KV cache is not preserved across model versions.**
11. **Fused adapters use packed tensors + masked gradients**, not physically separate expert parameters.

## 3. Evolution

12. **Split requires activation substructure and measured gain.** On tiny/random models it is often rejected; that is intended.
13. **Pruning restore changes the expert index** because routers are row-indexed. Lineage records the change.
14. **Consolidation is tested on synthetic models.** Fisher-weighted merge uses mean Fisher values per tensor (a documented approximation).
15. **Meta-learning is a simple bandit over strategies**, not a learned architecture controller.
16. **Mutation types are weight-level** (scale/noise/sparsify); architecture mutations beyond expert count are not implemented.

## 4. Continual learning

17. **Gradient projection is diagonal importance attenuation**, not full orthogonal GPM.
18. **EWC uses diagonal Fisher**, not Kronecker/block-diagonal.
19. **Distillation/LwF uses a frozen pre-update snapshot**; no task-boundary-aware teacher selection beyond the detector.
20. **No guarantee against catastrophic forgetting.** The platform measures it; a real-model study is required.
21. **Replay stores text samples**, subject to dataset licenses/privacy; retention policy is caller-owned.

## 5. Runtime and operations

22. **Zero-downtime is process-local.** Guarantees cover Python object lifetime, not network-level zero-downtime across replicas.
23. **No distributed inference load balancer.**
24. **Memory tiers L1/L2 are byte-budgeted in-process; on CPU there is no VRAM.** No GPU paging is claimed.
25. **No asynchronous NVMe prefetch implementation**; `prefetch` loads synchronously under the manager lock.
26. **Checkpoint compression is configured but not implemented**; the flag is reserved and documented.
27. **Drain timeout is cooperative**, not a hard kill.

## 6. Security and provenance

28. **A hash is not authenticity.** Ed25519 signatures are optional; unsigned manifests are labelled.
29. **No key management/HSM integration.** Private keys are supplied by the caller.
30. **Secret scanning is regex-based**, not a full entropy/ML scanner.
31. **No container image scanning or SLSA attestation.**
32. **Dependency vulnerability scanning (`pip-audit`) is not mandatory in CI**; SBOM generation is.
33. **Dashboard is localhost-oriented**, read-only and unauthenticated; exposing it publicly requires a reverse proxy with auth/TLS.
34. **No multi-tenant authorization model.**

## 7. Science

35. **Three seeds** in the protocol demo; normal-approximation CIs.
36. **No significance testing beyond CIs.**
37. **No energy measurement.**
38. **No real-model benchmark report.** Therefore no claim of improvement.
39. **Negative results are preserved** and may contradict marketing expectations.

## 8. Configuration/API

40. **Schema migrations cover v1/v2 → v3**; future migrations require code.
41. **Unknown config keys are rejected intentionally**; legacy configs must be migrated rather than silently accepted.
42. **In-process registries are JSON files**, not transactional databases; concurrent multi-process writers are not supported beyond atomic replace.
43. **No plugin discovery system**; extension requires code changes.

## 9. Status

Maximum honest status for the included evidence: **`SYNTHETICALLY_VALIDATED`**. Production readiness requires architecture-specific validation, GPU evidence, security sign-off and operational review.
