# Release Notes — D-MoE 3.0.0

**Release date:** 2026-11-30
**Status:** `SYNTHETICALLY_VALIDATED` (research preview; not production-ready)
**Tests:** 169 passing on CPU (+2 skipped CUDA tests)
**Python:** 3.10–3.12

## Highlights

### Configuration and correctness
- Pydantic v2 strict configuration (`extra="forbid"`), range/cross-field validation, schema 3 with v1/v2 migration.
- Trainer no longer reuses training samples as validation; explicit holdout + leakage detection; `VERIFIED_HOLDOUT` / `UNVERIFIED_NO_HOLDOUT` status.
- Training no longer holds a global inference lock.

### Expert Genome and evolution
- Persistent genome: identity, parents, generation, specialization, artifact hashes, provenance, mutations, evaluations, routing/activation stats, lifecycle.
- Atomic JSON registry with revisions and metadata rollback.
- Safetensors artifacts with SHA-256 and verification.
- Reversible bounded mutations; activation-clustering splits with gain/retention gates; utility + quarantine pruning with functional restore.
- UCB/epsilon-greedy meta-learning over evolution strategies with quality-first reward.
- Functional consolidation: activation signatures, masked-expert behavior vectors, Fisher-weighted merge and rollback.

### Continual learning
- Integrated online EWC, stratified replay, knowledge distillation, LwF, diagonal gradient projection, task-boundary and drift detectors.
- Each technique individually switchable; forgetting/BWT/FWT measured on task loaders.

### Runtime and memory
- `InferencePlane`: immutable versions, request leases, shadow mode, atomic promotion, draining, rollback, fingerprint checks.
- `ZeroDowntimeController`: isolated candidate training + policy-gated promotion.
- L1/L2/L3 expert memory with real safetensors persistence, LRU/LFU/hybrid eviction, leased-expert protection.
- Truthful backend capability matrix; optional vLLM control-plane adapter (never simulated).

### Routing
- Top-k, hierarchical, load-aware, confidence-aware, domain-aware and multi-objective adaptive strategies.
- Routing health monitor (saturation, under-utilization, collapse) and explicit fallback.

### Security and observability
- Artifact manifests, optional Ed25519 signatures, model registry with approvals/deployment history/rollback.
- Secret scan, SBOM generator, safe paths and safe deserialization.
- Metrics, Prometheus exposition, structured redacted logs, tracing, snapshots.
- Optional read-only dashboard with 10 panels, CSP and localhost binding.

### Distributed prerequisites
- Real 2-process gloo all-reduce/all-gather smoke.
- Sharded safetensors checkpoints with per-tensor digest verification.
- Expert placement planner explicitly labelled `PLANNED_NOT_EXECUTED`.

### Research automation
- Eight proposal-only agents + governance; forbidden production mutations rejected; human-only actions flagged.
- Digital twin with `SIMULATED`/`ESTIMATED` labels and no simulated quality claims.

### Science
- Multi-seed protocol with reproducibility manifest, 95% CI and Markdown report.
- Measured negative result preserved: no specialization gain on the tiny synthetic model.

## Breaking changes from 2.0
- `MoESystemConfig` is now Pydantic v2; unknown keys raise `ConfigError`.
- `AutonomousTrainer` no longer treats a buffer split as validation; pass `validation_dataset` for verified results.
- New config sections: `runtime`, `memory`, `genome`, `evolution`, `observability`, `distributed`.
- Package version is `3.0.0`; new `dmoe` CLI entry point.

## Verification

```bash
bash scripts/verify.sh
```

## Known limitations
See `KNOWN_LIMITATIONS.md`. No real checkpoint, GPU, live vLLM, multi-node execution or production claim.

## Upgrade notes
- Run `dmoe config-check <file>`; migration is automatic but unknown keys must be removed.
- If you relied on train/validation splitting from the buffer, provide an explicit holdout; otherwise results are marked unverified.
- Replace global-lock training with `InferencePlane` + `ZeroDowntimeController` for serving.
