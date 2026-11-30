# Multi-Agent Evolution — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Research-agent specialization, proposal protocol, governance, digital twin.
- **Implementation:** `dynamic_moe_system/intelligence/agents.py`, `digital_twin.py`
- **Verification:** `pytest tests/unit/test_intelligence.py -q`
- **Limitations:** Agents are rule-based and proposal-only; no agent-to-agent negotiation; no production mutation.

---

## 1. Agent Model

Each agent implements:

```text
analyze(context: dict) -> list[Proposal]
```

`Proposal` fields:

- `proposal_id`, `agent`, `role`;
- `title`, `hypothesis`;
- `evidence` (must cite context metrics);
- `experiment_spec`;
- `expected_metric`, `risk`;
- `requires_human`;
- `status`, `governance_reasons`.

Status: `PROPOSED`, `APPROVED_FOR_EXPERIMENT`, `REJECTED`, `BLOCKED_NEEDS_HUMAN`.

## 2. Evolution of Proposals

The "multi-agent evolution" is an evolution of **research proposals**, not of model weights:

1. Agents inspect context (validation status, expert count, metrics).
2. Each emits hypotheses and experiment specs.
3. Governance validates each spec.
4. Proposals are stored.
5. Humans or approved workflows decide whether to run them.
6. Results could inform future context, but no automatic loop is implemented.

## 3. Governance Rules

Forbidden actions (exact keys):

```text
promote_production
overwrite_production_checkpoint
disable_security
delete_experimental_data
modify_evaluation_criteria
alter_metrics
```

High-risk proposals without `requires_human` are blocked. Proposals flagged for human review are blocked until authorized.

## 4. Digital Twin

`DigitalTwin` estimates topology effects:

- memory;
- routing entropy;
- latency (linear heuristic);
- split/merge/prune/create operations;
- failure scenarios.

Every output includes `evidence_class: SIMULATED` or `ESTIMATED` and a disclaimer. `simulate_failure()` returns `verified: False` — it is a design scenario, not fault injection.

## 5. Boundaries

| Allowed | Forbidden |
| :--- | :--- |
| Read context metrics | Modify checkpoints |
| Propose experiments | Promote models |
| Estimate topology effects | Claim measured quality |
| Store proposals | Disable security |

## 6. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| Agent exception | Other agents continue |
| Forbidden action | `REJECTED` |
| High risk | `BLOCKED_NEEDS_HUMAN` |
| Unknown twin operation | `ValueError` |
| Twin would remove last expert | `applied=False` |

## 7. Limitations

- No inter-agent messaging or debate.
- No learning from proposal outcomes.
- No LLM-based reasoning.
- No economic/resource bidding.
- Twin latency is analytic, not measured.
- Proposal store has no deletion or retention policy.
- No human approval UI.

## 8. Verification

```bash
pytest tests/unit/test_intelligence.py -q
```

Observed: governed proposals only, forbidden actions rejected, twin labelled and no quality claim.
