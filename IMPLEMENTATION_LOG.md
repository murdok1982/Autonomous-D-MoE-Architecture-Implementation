# IMPLEMENTATION LOG

## 2026-11-30 — D-MoE 3.0 evolution

### Phase 0 — Forensic audit
- Re-ran the full D-MoE 2.0 suite in a Python 3.12 CPU environment: 98 passed.
- Verified packaging, CI and typed core gates.
- Identified the known defects: validation fallback, global inference lock, detached continual learning, silent config dropping, no genome/lineage, no zero-downtime runtime, no provenance registry, no distributed evidence.

### Phase A — Scientific foundation
- Replaced dataclass config with strict Pydantic v2 models, ranges, cross-field checks and schema migrations.
- Removed train-as-validation behavior; added explicit holdout, leakage detection and verification statuses.
- Integrated online EWC, replay, KD/LwF and diagonal gradient projection into `AutonomousTrainer`; added retention/forgetting task loaders.
- Added multi-seed protocol with reproducibility manifest, CI and Markdown report.

### Phase B — Genome and evolution
- Added `expert_genome` with safetensors artifacts, SHA-256, registry revisions, lineage and enforced lifecycle.
- Added reversible mutation, activation-clustering splitting with gain/retention gates, utility/quarantine pruning and functional restore.
- Added UCB/epsilon-greedy meta-learning with quality-first reward.
- Added activation/functional/Fisher consolidation with rollback.

### Phase C — Learning and routing
- Added advanced routing strategies and multi-objective scoring.
- Added routing health monitor and explicit fallback.
- Added task-boundary and drift detection.

### Phase D — Runtime
- Added immutable version handles, request leases, shadow mode, atomic promotion, draining and rollback.
- Added zero-downtime controller for isolated candidate training.
- Added L1/L2/L3 memory manager with leased-expert protection.
- Added truthful backend capability matrix and optional vLLM adapter.

### Phase E — Distributed prerequisites
- Added real 2-process gloo smoke; verified all-reduce 3.0.
- Added verified sharded safetensors checkpoints.
- Added placement planner labelled `PLANNED_NOT_EXECUTED`.

### Phase F — Research automation
- Added 8 proposal-only agents, governance rejection and human-only flags.
- Added digital twin labels and deterministic replay.

### Phase G — Hardening
- Added manifest hashes/signatures, model registry approvals/deployment history, secret scan and SBOM.
- Added metrics, Prometheus exposition, structured logs, tracing, snapshot and read-only dashboard.
- Added CI gates: lint, mypy, tests, demos, distributed smoke, SBOM/secret scan.

### Verification
- 169 tests pass, 2 skipped (CUDA-gated); ruff clean; mypy clean on 54 modules.
- Root pipeline passes.
- Zero-downtime demo: over 100 requests served during training; promotion/rollback OK.
- Multi-seed synthetic protocol: no specialization gain; negative result retained.
- Distributed smoke: 2 real processes, all-reduce verified.

### Problems encountered/fixed
1. Pydantic migration initially forced `require_validation_dataset=True` against legacy default; corrected to preserve compatibility while documenting strict mode.
2. Mutation relative-delta calculation compared a tensor with a shared-storage view; cloned before measurement.
3. Noise scaling produced full-norm perturbations; corrected to `strength * norm`.
4. Meta-learner repeatedly selected the first unexplored strategy; added an explored set.
5. Load-aware routing could not escape a saturated expert; saturation now masks to alternatives or least-loaded.
6. Manifest hash included `signature_algorithm` after hashing; algorithm/signer are now set before hash and signature remains excluded.
7. Consolidation router mask hook factory signature was inverted; fixed and covered by tests.
8. Shard corruption surfaced a raw safetensors error; normalized to `ShardError`.

### Decisions
- No global inference lock; versions + leases instead.
- Candidate promotion requires fingerprint verification and policy evidence.
- Genome promotion requires a passing evaluation and verified artifacts.
- Splits and pruning are reversible; prune restore records index changes.
- Distributed claims limited to executed gloo smoke/shards/planning.
- Negative synthetic results are published.
