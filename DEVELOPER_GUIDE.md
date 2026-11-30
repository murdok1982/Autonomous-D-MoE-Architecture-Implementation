# Developer Guide — D-MoE 3.0

## 1. Principles

1. Evidence before claims.
2. No placeholders, mock paths or fabricated metrics in production code.
3. Every structural mutation must be transactional or reversible.
4. No model promotion without a policy decision.
5. Synthetic, simulated, measured and verified data are distinct labels.
6. New dependencies require a maintenance/license/security review.

## 2. Repository layout

```text
dynamic_moe_system/
├── core/                 # events + policies
├── expert_genome/        # genomes, artifacts, lineage, registry
├── evolution/            # create/split/mutate/prune/meta
├── continual_learning/   # EWC, replay, KD/LwF, projection
├── routing/              # legacy adaptive + advanced strategies
├── consolidation/        # legacy validated merge + functional/Fisher
├── runtime/              # versions, inference, controller, memory, backends
├── security/             # paths, provenance, registry, scanner
├── observability/        # metrics, logs, traces, snapshot
├── dashboard/            # stdlib API + static SPA
├── distributed/          # gloo smoke, shards, placement
├── intelligence/         # agents, governance, digital twin
├── model_integration/    # loader, capabilities, discovery
├── benchmarks/           # datasets, evaluator, protocol, registry
└── experiments/          # reproducible scripts
```

## 3. Development setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,security]"
pre-commit install   # if configured
bash scripts/verify.sh
```

## 4. Adding a feature

1. Write/update the spec under `specs/`.
2. Define acceptance criteria with executable verification.
3. Implement the smallest complete module; no stubs.
4. Add unit + integration tests (and concurrency/security tests if relevant).
5. Update the requirements matrix and limitations.
6. Run `scripts/verify.sh`.
7. Record measured results only; preserve negative outcomes.

## 5. Configuration

- Models are Pydantic v2 with `extra="forbid"` and assignment validation.
- Add fields with explicit defaults, range constraints and cross-field validators.
- Bump `CONFIG_SCHEMA_VERSION` for breaking changes and add a migration branch.
- Never silently drop unknown keys.

## 6. Concurrency rules

- Never mutate the active model object.
- Train candidates on `copy.deepcopy(active.model)`.
- Use `InferencePlane.acquire()` leases around request work.
- Promotion is one reference swap under the plane lock; do not hold locks during inference/training.
- Verify candidate fingerprints after training and before promotion.
- Do not claim KV-cache preservation or CUDA-graph hot-swap; consult `runtime/backends.py`.

## 7. Evolution rules

- Any split/mutation/prune/merge must emit an auditable event.
- Splits require activation analysis, independent evaluation and retention checks.
- Mutations must be bounded and exactly revertible.
- Pruning requires quarantine; save an artifact before removal.
- Restoring an expert may change its index; record it in lineage.
- Meta-learning selects experiments; it does not promote.

## 8. Continual learning rules

- Never reuse training data as validation.
- Provide a versioned holdout or accept `UNVERIFIED_NO_HOLDOUT`.
- Detect identical train/validation content.
- Keep each technique switchable and log usage counters.
- Report forgetting/BWT/FWT with a stated loss convention.
- Do not claim “catastrophic forgetting solved”.

## 9. Security rules

- Validate every external path with `resolve_under_root` / `validate_checkpoint_path`.
- Prefer safetensors; `torch.load` only with `weights_only=True`.
- Hash exact bytes; never convert dtypes before hashing.
- Unsigned is not authentic; verify signatures when a trust root exists.
- Redact secrets before logging.
- Dashboard: GET-only, CSP, no data-driven `innerHTML`, localhost default.
- New HTTP endpoints require tests for traversal, headers and method restriction.

## 10. Testing taxonomy

| Marker/path | Scope |
| :--- | :--- |
| `tests/unit` | pure logic, schemas, algorithms |
| `tests/integration` | cross-module, runtime, trainer, distributed smoke |
| `tests/scientific` | protocol, reproducibility, ablations |
| `tests/security` | path traversal, provenance, registry |
| `tests/gpu` (`-m gpu`) | CUDA-only, skipped without hardware |

Required for a bug fix: a regression test that fails before and passes after.

## 11. Code style

- Python 3.10+, `from __future__ import annotations`.
- Ruff (E,F,I,B), line length 120.
- Mypy on typed core modules; new public modules should be mypy-clean.
- Specific exceptions (`ConfigError`, `PromotionRejected`, `MemoryPressureError`, ...).
- Docstrings state guarantees and limitations.

## 12. Release checklist

- [ ] All tasks in `.factory/TASKS.md` verified.
- [ ] 0 CRITICAL / 0 HIGH open security findings.
- [ ] Ruff, mypy, full tests, root pipeline, protocol demo and distributed smoke pass.
- [ ] README/report claims match `validation.py` evidence.
- [ ] Limitations updated.
- [ ] No secrets/large artifacts committed.
- [ ] Changelog and release notes updated.
