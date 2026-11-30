"""Evidence-driven research agents that can only propose experiments.

Agents analyze real metrics and produce hypotheses plus experiment specifications.
They cannot promote models, modify checkpoints, disable security controls, alter
evaluation data or change evaluation criteria.
"""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class AgentRole(str, Enum):
    ARCHITECTURE_RESEARCH = "architecture_research"
    EXPERT_EVOLUTION = "expert_evolution"
    TRAINING_OPTIMIZATION = "training_optimization"
    CONTINUAL_LEARNING = "continual_learning"
    ROUTING_OPTIMIZATION = "routing_optimization"
    SCIENTIFIC_VALIDATION = "scientific_validation"
    SECURITY_AUDIT = "security_audit"
    RESOURCE_OPTIMIZATION = "resource_optimization"
    GOVERNANCE = "governance"


class ProposalStatus(str, Enum):
    PROPOSED = "PROPOSED"
    APPROVED_FOR_EXPERIMENT = "APPROVED_FOR_EXPERIMENT"
    REJECTED = "REJECTED"
    BLOCKED_NEEDS_HUMAN = "BLOCKED_NEEDS_HUMAN"


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    proposal_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    agent: str
    role: AgentRole
    title: str
    hypothesis: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    experiment_spec: dict[str, Any] = Field(default_factory=dict)
    expected_metric: str = "quality"
    risk: str = "low"
    requires_human: bool = False
    status: ProposalStatus = ProposalStatus.PROPOSED
    governance_reasons: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class BaseAgent:
    role: AgentRole
    name: str

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        raise NotImplementedError

    def _proposal(
        self,
        title: str,
        hypothesis: str,
        evidence: dict[str, Any],
        experiment_spec: dict[str, Any],
        expected_metric: str = "quality",
        risk: str = "low",
        requires_human: bool = False,
    ) -> Proposal:
        return Proposal(
            agent=self.name,
            role=self.role,
            title=title,
            hypothesis=hypothesis,
            evidence=evidence,
            experiment_spec=experiment_spec,
            expected_metric=expected_metric,
            risk=risk,
            requires_human=requires_human,
        )


class ArchitectureResearchAgent(BaseAgent):
    role = AgentRole.ARCHITECTURE_RESEARCH
    name = "architecture_research_agent"

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        proposals: list[Proposal] = []
        validation = context.get("validation", {})
        if validation.get("status") not in {"REAL_MODEL_VALIDATED", "BENCHMARK_VALIDATED"}:
            proposals.append(
                self._proposal(
                    "Evaluate a real pre-trained MoE checkpoint",
                    "Wiring and synthetic results cannot establish real-model quality; a held-out evaluation on a local pre-trained MoE is required.",
                    {"validation_status": validation.get("status"), "reason": "no_real_model_evidence"},
                    {"protocol": "real_model_eval", "requires_checkpoint": True, "downloads_models": False},
                    expected_metric="perplexity",
                )
            )
        experts = context.get("experts", [])
        if len(experts) >= 8:
            proposals.append(
                self._proposal(
                    "Evaluate functional consolidation of redundant experts",
                    "A large expert population may contain functionally redundant members; consolidation should be tested with a functional similarity gate and rollback.",
                    {"expert_count": len(experts)},
                    {"protocol": "consolidation_ablation", "strategy": "functional", "require_rollback": True},
                    expected_metric="quality_per_param",
                )
            )
        return proposals


class ExpertEvolutionAgent(BaseAgent):
    role = AgentRole.EXPERT_EVOLUTION
    name = "expert_evolution_agent"

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        proposals: list[Proposal] = []
        for expert in context.get("experts", []):
            utility = expert.get("utility")
            if utility is not None and utility < 0.05:
                proposals.append(
                    self._proposal(
                        f"Quarantine low-utility expert {expert.get('expert_id', '?')}",
                        "Low utility may indicate redundancy, but pruning requires quarantine plus domain-quality checks.",
                        {"expert": expert},
                        {
                            "protocol": "prune_with_quarantine",
                            "expert_id": expert.get("expert_id"),
                            "quarantine_cycles": 2,
                            "require_domain_eval": True,
                        },
                        expected_metric="quality_retention",
                        risk="medium",
                    )
                )
        domains = context.get("domains", {})
        if len(domains) >= 4 and context.get("expert_count", 0) < 6:
            proposals.append(
                self._proposal(
                    "Test activation-clustering split for heterogeneous domain load",
                    "Several recurring domains may share an expert; a split is justified only if activation clustering shows substructure and a held-out gain.",
                    {"domains": domains, "expert_count": context.get("expert_count", 0)},
                    {"protocol": "expert_split", "require_activation_clustering": True, "min_gain": 0.0},
                    expected_metric="specialized_loss",
                )
            )
        return proposals


class TrainingOptimizationAgent(BaseAgent):
    role = AgentRole.TRAINING_OPTIMIZATION
    name = "training_optimization_agent"

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        metrics = context.get("training", {})
        proposals: list[Proposal] = []
        if metrics.get("tokens_per_second") is not None and metrics["tokens_per_second"] < 10:
            proposals.append(
                self._proposal(
                    "Ablate gradient accumulation and batch size",
                    "Low throughput may be caused by tiny batches; test accumulation without changing evaluation criteria.",
                    {"tokens_per_second": metrics["tokens_per_second"]},
                    {"protocol": "training_config_ablation", "variables": ["batch_size", "gradient_accumulation_steps"], "seeds": 3},
                    expected_metric="tokens_per_second",
                )
            )
        return proposals


class ContinualLearningAgent(BaseAgent):
    role = AgentRole.CONTINUAL_LEARNING
    name = "continual_learning_agent"

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        report = context.get("continual", {})
        tolerance = float(context.get("config", {}).get("forgetting_tolerance", 0.05))
        forgetting = report.get("forgetting")
        if forgetting is not None and forgetting > tolerance:
            return [
                self._proposal(
                    "Ablate EWC, replay and LwF to reduce measured forgetting",
                    "Measured forgetting exceeds tolerance; each technique must be switched on/off and evaluated on held-out task suites.",
                    {"forgetting": forgetting, "tolerance": tolerance},
                    {
                        "protocol": "continual_ablation",
                        "variants": ["ewc", "replay", "lwf", "ewc+replay", "all"],
                        "seeds": 3,
                    },
                    expected_metric="forgetting",
                    risk="medium",
                )
            ]
        return []


class RoutingOptimizationAgent(BaseAgent):
    role = AgentRole.ROUTING_OPTIMIZATION
    name = "routing_optimization_agent"

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        health = context.get("routing", {})
        proposals: list[Proposal] = []
        if health.get("fallback_recommended") or "routing_collapse" in health.get("issues", []):
            proposals.append(
                self._proposal(
                    "Calibrate multi-objective routing weights",
                    "Routing health flags collapse/saturation; weights must be fitted on measured quality, not invented.",
                    {"routing_health": health},
                    {"protocol": "routing_calibration", "grid": "documented", "objectives": ["quality", "latency", "cost", "imbalance"]},
                    expected_metric="quality_imbalance_tradeoff",
                )
            )
        return proposals


class ScientificValidationAgent(BaseAgent):
    role = AgentRole.SCIENTIFIC_VALIDATION
    name = "scientific_validation_agent"

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        experiments = context.get("experiments", [])
        seeds = {item.get("seed") for item in experiments if item.get("seed") is not None}
        proposals: list[Proposal] = []
        if len(seeds) < int(context.get("config", {}).get("min_seeds_for_benchmark", 3)):
            proposals.append(
                self._proposal(
                    "Run multi-seed benchmark with confidence intervals",
                    "Fewer than three seeds cannot support a stable comparative claim.",
                    {"seeds_observed": sorted(seeds)},
                    {"protocol": "multi_seed_benchmark", "min_seeds": 3, "report_ci": True},
                    expected_metric="stability",
                )
            )
        return proposals


class SecurityAuditAgent(BaseAgent):
    role = AgentRole.SECURITY_AUDIT
    name = "security_audit_agent"

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        security = context.get("security", {})
        proposals: list[Proposal] = []
        unsigned = security.get("unsigned_models", 0)
        if unsigned:
            proposals.append(
                self._proposal(
                    "Sign artifact manifests with Ed25519",
                    "A hash detects corruption but not authorship; unsigned artifacts must be labelled unauthenticated.",
                    {"unsigned_models": unsigned},
                    {"protocol": "sign_manifests", "algorithm": "ed25519", "mutates_production": False},
                    expected_metric="provenance_coverage",
                    risk="medium",
                    requires_human=True,
                )
            )
        findings = security.get("secret_findings", [])
        if findings:
            proposals.append(
                self._proposal(
                    "Rotate and remove exposed credentials",
                    "Secret scanning found credential-shaped strings; rotation is mandatory and cannot be automated blindly.",
                    {"findings": findings[:10]},
                    {"protocol": "credential_rotation", "requires_human": True},
                    expected_metric="security_findings",
                    risk="high",
                    requires_human=True,
                )
            )
        return proposals


class ResourceOptimizationAgent(BaseAgent):
    role = AgentRole.RESOURCE_OPTIMIZATION
    name = "resource_optimization_agent"

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        memory = context.get("memory", {})
        proposals: list[Proposal] = []
        if float(memory.get("l1_pressure", 0.0)) > 0.85:
            proposals.append(
                self._proposal(
                    "Measure expert prefetch and eviction policy under load",
                    "High memory pressure risks rejects; compare LRU/LFU/hybrid with active leases and never evict leased experts.",
                    {"memory": memory},
                    {"protocol": "memory_policy_benchmark", "policies": ["lru", "lfu", "hybrid"], "measure_rejections": True},
                    expected_metric="memory_rejection_rate",
                )
            )
        return proposals


class GovernanceAgent(BaseAgent):
    role = AgentRole.GOVERNANCE
    name = "governance_agent"

    FORBIDDEN_KEYS = {
        "promote_production": True,
        "overwrite_production_checkpoint": True,
        "disable_security": True,
        "delete_experimental_data": True,
        "modify_evaluation_criteria": True,
        "alter_metrics": True,
    }

    def validate(self, proposal: Proposal) -> Proposal:
        reasons: list[str] = []
        spec = proposal.experiment_spec
        for key, forbidden in self.FORBIDDEN_KEYS.items():
            if spec.get(key) == forbidden:
                reasons.append(f"forbidden_action:{key}")
        if proposal.risk in {"high"} and not proposal.requires_human:
            reasons.append("high_risk_requires_human")
        if proposal.requires_human:
            reasons.append("requires_human_authorization")
        if reasons:
            proposal.governance_reasons = reasons
            proposal.status = (
                ProposalStatus.BLOCKED_NEEDS_HUMAN
                if any(reason.startswith("requires_human") or reason.startswith("high_risk") for reason in reasons)
                else ProposalStatus.REJECTED
            )
        else:
            proposal.governance_reasons = ["experiment_only_no_production_mutation"]
            proposal.status = ProposalStatus.APPROVED_FOR_EXPERIMENT
        return proposal

    def analyze(self, context: dict[str, Any]) -> list[Proposal]:
        return []


class ProposalStore:
    def __init__(self, path: str, max_proposals: int = 5_000) -> None:
        self.path = os.path.abspath(os.path.expanduser(path))
        self.max_proposals = max(1, max_proposals)
        self._lock = threading.Lock()
        self._proposals: list[dict[str, Any]] = []
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as handle:
                self._proposals = json.load(handle).get("proposals", [])

    def add(self, proposals: list[Proposal]) -> None:
        with self._lock:
            self._proposals.extend(proposal.to_dict() for proposal in proposals)
            if len(self._proposals) > self.max_proposals:
                self._proposals = self._proposals[-self.max_proposals :]
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            temporary = self.path + ".tmp"
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump({"schema_version": 1, "proposals": self._proposals}, handle, indent=2, sort_keys=True)
            os.replace(temporary, self.path)

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._proposals)


class AutonomousResearchOrchestrator:
    def __init__(self, store_path: str = "./checkpoints/research_proposals.json") -> None:
        self.agents: list[BaseAgent] = [
            ArchitectureResearchAgent(),
            ExpertEvolutionAgent(),
            TrainingOptimizationAgent(),
            ContinualLearningAgent(),
            RoutingOptimizationAgent(),
            ScientificValidationAgent(),
            SecurityAuditAgent(),
            ResourceOptimizationAgent(),
        ]
        self.governance = GovernanceAgent()
        self.store = ProposalStore(store_path)

    def run(self, context: dict[str, Any]) -> list[Proposal]:
        proposals: list[Proposal] = []
        for agent in self.agents:
            try:
                produced = agent.analyze(context)
            except Exception:  # noqa: BLE001 - one agent must not stop the rest
                produced = []
            proposals.extend(self.governance.validate(proposal) for proposal in produced)
        self.store.add(proposals)
        return proposals

    def report(self, context: dict[str, Any]) -> dict[str, Any]:
        proposals = self.run(context)
        return {
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "proposals": [proposal.to_dict() for proposal in proposals],
            "approved_for_experiment": sum(
                1 for proposal in proposals if proposal.status is ProposalStatus.APPROVED_FOR_EXPERIMENT
            ),
            "blocked": sum(1 for proposal in proposals if proposal.status is ProposalStatus.BLOCKED_NEEDS_HUMAN),
            "rejected": sum(1 for proposal in proposals if proposal.status is ProposalStatus.REJECTED),
            "note": "Proposals are experiments only; no production mutation is performed.",
        }
