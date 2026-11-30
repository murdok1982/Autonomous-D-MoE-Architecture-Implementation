"""Autonomous research agents, governance and digital-twin evidence labels."""

from __future__ import annotations

from dynamic_moe_system.intelligence import (
    AutonomousResearchOrchestrator,
    DigitalTwin,
    EvidenceClass,
    ProposalStatus,
    TwinExpert,
    TwinTopology,
)


def test_agents_produce_governed_experiments_only(tmp_path):
    orchestrator = AutonomousResearchOrchestrator(store_path=str(tmp_path / "proposals.json"))
    context = {
        "validation": {"status": "SYNTHETICALLY_VALIDATED"},
        "experts": [{"expert_id": "e3", "utility": 0.01}],
        "expert_count": 3,
        "domains": {"code": 10, "math": 10, "law": 10, "bio": 10},
        "continual": {"forgetting": 0.4},
        "routing": {"issues": ["routing_collapse"], "fallback_recommended": True},
        "security": {"unsigned_models": 1, "secret_findings": [{"path": "x"}]},
        "experiments": [{"seed": 1}],
        "memory": {"l1_pressure": 0.95},
        "training": {"tokens_per_second": 3.0},
    }
    proposals = orchestrator.run(context)
    assert proposals
    assert all(proposal.status is not ProposalStatus.PROPOSED for proposal in proposals)
    assert not any("promote_production" in proposal.experiment_spec for proposal in proposals)
    blocked = [proposal for proposal in proposals if proposal.status is ProposalStatus.BLOCKED_NEEDS_HUMAN]
    assert blocked  # secret rotation is human-only
    report = orchestrator.report(context)
    assert report["approved_for_experiment"] >= 1


def test_governance_rejects_forbidden_actions(tmp_path):
    from dynamic_moe_system.intelligence.agents import GovernanceAgent, Proposal

    proposal = Proposal(
        agent="test",
        role="expert_evolution",
        title="bad",
        hypothesis="bad",
        experiment_spec={"promote_production": True},
    )
    result = GovernanceAgent().validate(proposal)
    assert result.status is ProposalStatus.REJECTED
    assert any("forbidden_action" in reason for reason in result.governance_reasons)


def test_decision_engine_ranks_and_limits_experiments(tmp_path):
    from dynamic_moe_system.intelligence import Decision, DecisionEngine
    from dynamic_moe_system.intelligence.agents import Proposal

    high = Proposal(
        agent="a", role="expert_evolution", title="high", hypothesis="h",
        experiment_spec={"expected_quality_gain": 0.2, "estimated_cost": 0.1},
        status="APPROVED_FOR_EXPERIMENT",
    )
    low = Proposal(
        agent="b", role="routing_optimization", title="low", hypothesis="h",
        experiment_spec={"expected_quality_gain": -0.1, "estimated_cost": 5.0},
        status="APPROVED_FOR_EXPERIMENT", risk="medium",
    )
    decisions = DecisionEngine(max_experiments_per_cycle=1).decide([low, high])
    assert decisions[0].proposal_id == high.proposal_id
    assert decisions[0].decision is Decision.RUN_EXPERIMENT
    assert decisions[1].decision is Decision.DEFER


def test_digital_twin_is_labelled_and_does_not_claim_quality():
    topology = TwinTopology(
        experts=[
            TwinExpert("e0", params=1000, memory_bytes=2000, activation_share=0.5),
            TwinExpert("e1", params=1000, memory_bytes=2000, activation_share=0.5),
        ]
    )
    twin = DigitalTwin(topology, seed=7)
    report = twin.estimate_step(
        [
            {"kind": "split", "source": "e0"},
            {"kind": "routing", "temperature": 1.2},
        ]
    )
    assert report["evidence_class"] == EvidenceClass.SIMULATED.value
    assert "quality" not in report["after"]
    assert report["delta"]["experts"] == 1
    assert report["delta"]["memory_bytes"] > 0
    assert twin.estimate_step([])["evidence_class"] == "SIMULATED"
    # Replay is deterministic given the current topology.
    current = topology.clone()
    first = DigitalTwin(current, seed=7).replay([{"kind": "prune", "source": "e1"}])["after"]["experts"]
    second = DigitalTwin(current, seed=7).replay([{"kind": "prune", "source": "e1"}])["after"]["experts"]
    assert first == second
