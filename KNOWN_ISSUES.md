# KNOWN ISSUES

This file is kept for traceability. The authoritative, expanded register is `KNOWN_LIMITATIONS.md`.

## Resolved in 3.0
- Train/validation leakage through buffer splitting — resolved with explicit holdout + leakage detection.
- Global inference lock during training — resolved with `InferencePlane` leases/version swapping.
- Continual learning not wired into the trainer — resolved with `ContinualLearningEngine`.
- Silent config key dropping — resolved with strict Pydantic v2.
- No expert identity/lineage — resolved with Expert Genome.
- No reversible pruning/splitting — resolved with snapshots, artifacts, quarantine and rollback.
- No provenance registry — resolved with manifests, optional Ed25519 and ModelRegistry.

## Still open
1. No real pre-trained MoE checkpoint evaluated.
2. No GPU/CUDA execution evidence.
3. No live vLLM engine.
4. No multi-node/expert-parallel execution.
5. Synthetic datasets dominate; no real-language quality claim.
6. Three seeds only in the protocol demo; normal-approximation CI.
7. Gradient projection is diagonal attenuation, not full orthogonal GPM.
8. Prune restore changes expert index (router row order).
9. JSON registries are single-writer; no cross-process transaction.
10. Dashboard is unauthenticated/read-only and localhost-oriented.
11. No human evaluation or independent scientific review.
12. No energy measurements.
13. Fused adapters use masked gradients, not physically separate expert parameters.
14. `torch.compile`/CUDA graph hot-swap not supported or claimed.
15. Checkpoint compression flag is reserved, not implemented.

See `KNOWN_LIMITATIONS.md` for the full list and `SECURITY_AUDIT.md` for security status.
