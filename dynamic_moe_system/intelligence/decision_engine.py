"""Decision engine: turns proposals into governed experiment decisions.

It does not execute experiments or promote models.  It ranks proposals using
expected metric impact, cost and risk, then applies governance constraints.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from dynamic_moe_system.intelligence.agents import Proposal, ProposalStatus


class Decision(str, Enum):
    RUN_EXPERIMENT = "RUN_EXPERIMENT"
    DEFER = "DEFER"
    REJECT = "REJECT"
    NEEDS_HUMAN = "NEEDS_HUMAN"


@dataclass
class DecisionRecord:
    decision_id: str
    proposal_id: str
    decision: Decision
    score: float
    reasons: list[str] = field(default_factory=list)
    estimated_cost: float = 0.0
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "proposal_id": self.proposal_id,
            "decision": self.decision.value,
            "score": self.score,
            "reasons": list(self.reasons),
            "estimated_cost": self.estimated_cost,
            "created_at": self.created_at,
        }


class DecisionEngine:
    RISK_PENALTY = {"low": 0.0, "medium": 0.2, "high": 0.6}
    COST_WEIGHT = 0.1

    def __init__(self, max_experiments_per_cycle: int = 3) -> None:
        self.max_experiments_per_cycle = max_experiments_per_cycle

    def score(self, proposal: Proposal) -> float:
        expected = float(proposal.experiment_spec.get("expected_quality_gain", 0.0))
        cost = float(proposal.experiment_spec.get("estimated_cost", 1.0))
        risk = self.RISK_PENALTY.get(proposal.risk, 0.5)
        return expected - self.COST_WEIGHT * max(cost, 0.0) - risk

    def decide(self, proposals: list[Proposal]) -> list[DecisionRecord]:
        decisions: list[DecisionRecord] = []
        runnable = 0
        for proposal in sorted(proposals, key=self.score, reverse=True):
            reasons: list[str] = []
            if proposal.status in {ProposalStatus.REJECTED, ProposalStatus.BLOCKED_NEEDS_HUMAN}:
                decision = Decision.NEEDS_HUMAN if proposal.status is ProposalStatus.BLOCKED_NEEDS_HUMAN else Decision.REJECT
                reasons.extend(proposal.governance_reasons or ["governance_blocked"])
            elif proposal.status is not ProposalStatus.APPROVED_FOR_EXPERIMENT:
                decision = Decision.DEFER
                reasons.append("proposal_not_approved_for_experiment")
            elif runnable >= self.max_experiments_per_cycle:
                decision = Decision.DEFER
                reasons.append("cycle_experiment_budget_exhausted")
            elif self.score(proposal) <= -0.5:
                decision = Decision.DEFER
                reasons.append("negative_expected_value")
            else:
                decision = Decision.RUN_EXPERIMENT
                runnable += 1
                reasons.append("governed_experiment_only")
            decisions.append(
                DecisionRecord(
                    decision_id=uuid.uuid4().hex[:12],
                    proposal_id=proposal.proposal_id,
                    decision=decision,
                    score=round(self.score(proposal), 6),
                    reasons=reasons,
                    estimated_cost=float(proposal.experiment_spec.get("estimated_cost", 1.0)),
                )
            )
        return decisions
