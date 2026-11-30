# Decision Engine — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Policy evaluation, governance decisions, promotion gates, human override.
- **Implementation:** `core/policies.py`, `expert_genome/manager.py`, `security/model_registry.py`, `intelligence/agents.py`
- **Verification:** `tests/integration/test_zero_downtime_runtime.py`; `tests/security/test_provenance_registry.py`; `tests/unit/test_intelligence.py`
- **Limitations:** Evidence inputs are trusted; no cryptographic binding; human override bypasses gates.

---

## 1. Decision Surfaces

| Decision | Engine | Output |
| :--- | :--- | :--- |
| Promote model version | `PromotionPolicy` | `GateResult` |
| Promote expert genome | `ExpertGenomeManager` | transition or error |
| Approve model artifact | `ModelRegistry.approve` | approval record |
| Deploy model | `ModelRegistry.promote` | deployment record |
| Accept research proposal | `GovernanceAgent` | proposal status |
| Prune expert | `ExpertUtilityScorer` + quarantine | `PruneDecision` |

## 2. Promotion Policy

Checks (configurable):

1. unit + integration tests;
2. independent holdout dataset;
3. quality improvement ≥ threshold;
4. loss regression ≤ bound;
5. optional shadow sample count;
6. artifact manifest verified;
7. optional signature verified;
8. zero critical/high security findings.

Any failure yields `FAIL` with reasons. Human override is allowed only when configured and explicitly flagged; it is recorded in `details.override`.

## 3. Model Registry

Approval requires:

- manifest verification (unless explicitly disabled);
- `unit_tests` and `integration_tests` evidence;
- zero critical/high security findings;
- non-empty evidence.

Promotion requires a successful approval and `manifest_verified`. Rollback requires a previous `ROLLED_BACK` version.

## 4. Expert Genome Gate

`APPROVED`/`ACTIVE` require:

- at least one artifact;
- every artifact hash verifies;
- latest evaluation `passed=True`.

`SHADOW_VALIDATION` requires weights but not evaluation.

## 5. Governance

Research proposals are limited to experiments. Forbidden production mutations are rejected; high-risk proposals require human authorization.

## 6. Decision Record

`PolicyDecision` contains:

- `decision_id`, `subject`, `decision`, `policy`;
- `reasons`, `evidence`, `created_at`;
- `human_approved`.

`allowed` is true only for `PASS`.

## 7. Failure Behavior

| Condition | Decision |
| :--- | :--- |
| Missing tests | FAIL |
| Missing holdout | FAIL |
| Quality regression | FAIL |
| Loss above bound | FAIL |
| Manifest unverified | FAIL |
| Security findings | FAIL |
| Human override | PASS with `override=true` |
| No approval on registry | `RegistryError` |

## 8. Limitations

- `PromotionEvidence` is caller-supplied and not signed.
- No separation-of-duties between evaluator and promoter.
- Human override is a single boolean.
- No policy versioning or change history beyond code.
- No automated re-evaluation after rollback.
- No formal verification of policy logic.

## 9. Verification

```bash
pytest tests/integration/test_zero_downtime_runtime.py \
       tests/security/test_provenance_registry.py \
       tests/unit/test_intelligence.py -q
```
