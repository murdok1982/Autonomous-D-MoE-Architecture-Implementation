# Release Criteria — D-MoE 3.0

- **Status:** `ACTIVE`
- **Scope:** Objective gates for research vs production release.
- **Implementation:** Cross-cutting.
- **Verification:** Commands below.
- **Limitations:** Production criteria are deliberately unmet.

---

## 1. Release Tiers

| Tier | Meaning | Allowed claims |
| :--- | :--- | :--- |
| `RESEARCH_PREVIEW` | CPU/synthetic mechanics | "synthetic mechanics validated" |
| `RESEARCH_RELEASE` | Full test suite + synthetic protocol | "CPU synthetic research platform" |
| `PRODUCTION_CANDIDATE` | Real-model + security + ops evidence | "candidate", not production |
| `PRODUCTION_READY` | Human audit + operations | production claims allowed |

D-MoE 3.0 targets `RESEARCH_RELEASE`.

## 2. Research Release Checklist

- [x] Full test suite passes: 169 passed, 0 failed.
- [x] Two GPU tests skipped with an explicit reason.
- [x] Lint configured (`ruff`).
- [x] Scoped mypy configured.
- [x] Strict config with schema migration.
- [x] Zero-downtime synthetic demo passes.
- [x] Multi-seed synthetic protocol produces a report.
- [x] Negative results reported honestly.
- [x] Security tests pass.
- [x] Dashboard read-only with headers.
- [x] Documentation states limitations.
- [x] No production-readiness claim.

## 3. Production Candidate Checklist (Not Met)

- [ ] Real pre-trained MoE checkpoint loaded.
- [ ] Held-out real-corpus evaluation with ≥ 5 seeds.
- [ ] Compute-matched baseline comparison.
- [ ] GPU execution and VRAM measurement.
- [ ] Live vLLM or equivalent engine validation.
- [ ] Multi-node/NCCL validation (if claimed).
- [x] Internal adversarial security audit; external independent audit remains required for production.
- [ ] Authn/authz for any network surface.
- [ ] Load/soak/fault-injection testing.
- [ ] Operational runbooks and alerting.
- [ ] Human/linguistic evaluation.
- [ ] Data/licence review.
- [ ] Reproducible container/lockfile.
- [ ] Incident response plan.

## 4. Production Ready Checklist (Not Met)

- [ ] All production-candidate items.
- [ ] External human sign-off.
- [ ] SLOs and monitoring.
- [ ] Rollback drill with real traffic.
- [ ] Key management and rotation.
- [ ] Compliance review.
- [ ] Independent reproduction.

## 5. Hard Blockers

The following automatically block a production claim:

1. Synthetic results presented as real.
2. Missing manifest or unverified artifact on promoted model.
3. Open CRITICAL/HIGH security finding.
4. Skipped essential test without recorded reason.
5. No human approval for high-risk change.
6. No real-model evidence.
7. No GPU evidence when GPU is part of the claim.
8. No multi-node evidence when multi-node is part of the claim.

## 6. Release Evidence Bundle

A release should include:

- git commit hash;
- test output;
- lint/type output;
- benchmark report and raw records;
- security audit;
- artifact manifests and hashes;
- environment/hardware manifest;
- known limitations;
- changelog.

## 7. Current Decision

**`RESEARCH_RELEASE`**: approved in principle, subject to the repository owner's review. **`PRODUCTION_READY`**: not approved and must not be claimed.

## 8. Verification

```bash
pytest tests/ -q
python -m experiments.zero_downtime_demo
python -m experiments.protocol_demo
```

## 9. Limitations

- This document defines criteria; it does not certify them.
- No external reviewer has signed off.
- Criteria may evolve, but cannot be relaxed retroactively for a release already claimed.
