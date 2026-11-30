# Autonomous Orchestrator — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED` for proposal generation and governance
- **Scope:** Research-agent orchestration, proposal storage, governance, boundaries.
- **Implementation:** `dynamic_moe_system/intelligence/agents.py`, `dynamic_moe_system/orchestrator.py`, `dynamic_moe_system/autonomous_trainer.py`
- **Verification:** `pytest tests/unit/test_intelligence.py -q`
- **Limitations:** Agents are rule-based; proposals are never auto-executed; no LLM agent loop; no production autonomy.

---

## 1. Two Different "Orchestrators"

| Name | Role | Mutates state? |
| :--- | :--- | :--- |
| `AutonomousTrainer` | Runs training cycles and rollbacks | Yes, within model/checkpoints |
| `AutonomousResearchOrchestrator` | Runs research agents and stores proposals | No, proposals only |

The term "autonomous" is bounded: training can execute configured operations; research agents can only propose.

## 2. Research Orchestrator

`AutonomousResearchOrchestrator`:

- instantiates 8 specialized agents;
- runs each agent's `analyze(context)`;
- passes each proposal through `GovernanceAgent.validate()`;
- persists proposals atomically;
- returns counts of approved-for-experiment, blocked and rejected.

Agents are isolated: one agent exception does not stop the rest.

## 3. Agents

| Agent | Focus |
| :--- | :--- |
| `ArchitectureResearchAgent` | Real-model evaluation gap, consolidation |
| `ExpertEvolutionAgent` | Split/prune/mutation experiments |
| `TrainingOptimizationAgent` | LR/batch/optimizer experiments |
| `ContinualLearningAgent` | EWC/replay/KD ablations |
| `RoutingOptimizationAgent` | Strategy comparison |
| `ScientificValidationAgent` | Protocol/seed/evidence gaps |
| `SecurityAuditAgent` | Manifest/signature/secret findings |
| `ResourceOptimizationAgent` | Memory/batch/latency experiments |

## 4. Governance

`GovernanceAgent.FORBIDDEN_KEYS` blocks proposals that request:

- production promotion;
- production checkpoint overwrite;
- disabling security;
- deleting experimental data;
- modifying evaluation criteria;
- altering metrics.

High-risk proposals without `requires_human` are blocked. All proposals require human authorization when flagged.

## 5. Proposal Store

Atomic JSON with schema version, proposal list and `os.replace`. It has no update/delete API.

## 6. Boundaries

The orchestrator:

- does not call `InferencePlane.promote`;
- does not modify checkpoints;
- does not change config;
- does not execute experiment specs.

A human or a separate approved workflow must execute an approved proposal.

## 7. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| Agent raises | Proposal list from that agent is empty; others continue |
| Forbidden action | Rejected or blocked |
| High risk without human | `BLOCKED_NEEDS_HUMAN` |
| Store write fails | Exception; no partial file |

## 8. Limitations

- No LLM reasoning; heuristics only.
- No feedback loop from experiment results into agent behavior.
- No automatic execution of approved proposals.
- No multi-user identity or approval workflow.
- Proposal quality is not evaluated.
- `orchestrator.py` legacy pipeline is separate from the research orchestrator and is not fully typed.

## 9. Verification

```bash
pytest tests/unit/test_intelligence.py -q
```
