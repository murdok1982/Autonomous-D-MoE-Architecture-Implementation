"""Utility-aware expert pruning with quarantine and functional restoration."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, cast

import torch
import torch.nn as nn

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.config import UtilityConfig
from dynamic_moe_system.core.events import EventBus, EventType
from dynamic_moe_system.expert_genome.manager import ExpertGenomeManager
from dynamic_moe_system.expert_genome.models import GenomeState


@dataclass
class ExpertUtilityEvidence:
    expert_id: str
    activation_frequency: float
    marginal_loss_contribution: float = 0.0
    specialization_score: float = 0.0
    validation_gain: float = 0.0
    redundancy: float = 0.0
    resource_cost: float = 0.0
    rare_domain: bool = False
    protected: bool = False
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class UtilityScore:
    expert_id: str
    utility: float
    components: dict[str, float]
    protected: bool
    rare_domain: bool

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class PruneDecision:
    expert_id: str
    utility: float
    action: str  # keep | quarantine | prune
    reason: str
    quarantine_cycles: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class PruneResult:
    pruned: bool
    expert_id: str
    expert_index: int | None = None
    archived_artifact: str | None = None
    rolled_back: bool = False
    reason: str = ""
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class ExpertUtilityScorer:
    def __init__(self, config: UtilityConfig | None = None) -> None:
        self.config = config or UtilityConfig()

    def score(self, evidence: ExpertUtilityEvidence) -> UtilityScore:
        c = self.config
        positive = (
            c.weight_activation * evidence.activation_frequency
            + c.weight_loss_reduction * evidence.marginal_loss_contribution
            + c.weight_specialization * evidence.specialization_score
            + c.weight_validation_gain * evidence.validation_gain
        )
        negative = (
            c.weight_redundancy * evidence.redundancy
            + c.weight_resource_cost * evidence.resource_cost
        )
        # Rare-domain experts receive a protection bonus instead of being pruned
        # for low average activation.
        rare_bonus = 0.15 if evidence.rare_domain else 0.0
        utility = max(0.0, min(1.0, positive - negative + rare_bonus))
        return UtilityScore(
            expert_id=evidence.expert_id,
            utility=round(utility, 6),
            components={
                "activation_frequency": evidence.activation_frequency,
                "marginal_loss_contribution": evidence.marginal_loss_contribution,
                "specialization_score": evidence.specialization_score,
                "validation_gain": evidence.validation_gain,
                "redundancy": evidence.redundancy,
                "resource_cost": evidence.resource_cost,
                "rare_bonus": rare_bonus,
            },
            protected=evidence.protected,
            rare_domain=evidence.rare_domain,
        )


class QuarantineManager:
    """Persistent quarantine cycles; pruning only happens after N clean cycles."""

    def __init__(self, path: str, required_cycles: int = 2) -> None:
        self.path = os.path.abspath(os.path.expanduser(path))
        self.required_cycles = required_cycles
        self._entries: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as handle:
            self._entries = json.load(handle).get("entries", {})

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump({"schema_version": 1, "entries": self._entries}, handle, indent=2, sort_keys=True)
        os.replace(temporary, self.path)

    def observe(self, expert_id: str, utility: float, below_threshold: bool) -> int:
        entry = self._entries.setdefault(
            expert_id,
            {"cycles": 0, "first_seen": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
        )
        if below_threshold:
            entry["cycles"] = int(entry.get("cycles", 0)) + 1
            entry["utility"] = utility
            entry["last_seen"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        else:
            entry["cycles"] = 0
            entry["utility"] = utility
        self._save()
        return int(entry["cycles"])

    def cycles(self, expert_id: str) -> int:
        return int(self._entries.get(expert_id, {}).get("cycles", 0))

    def clear(self, expert_id: str) -> None:
        self._entries.pop(expert_id, None)
        self._save()


class ExpertPruner:
    def __init__(
        self,
        adapter: MoEAdapter,
        scorer: ExpertUtilityScorer | None = None,
        quarantine: QuarantineManager | None = None,
        manager: ExpertGenomeManager | None = None,
        events: EventBus | None = None,
    ) -> None:
        self.adapter = adapter
        self.scorer = scorer or ExpertUtilityScorer()
        self.quarantine = quarantine or QuarantineManager("./checkpoints/quarantine.json")
        self.manager = manager
        self.events = events

    def decide(self, evidence: ExpertUtilityEvidence) -> PruneDecision:
        score = self.scorer.score(evidence)
        below = score.utility < self.scorer.config.prune_threshold
        protected = evidence.protected or score.protected or evidence.rare_domain
        if protected:
            return PruneDecision(evidence.expert_id, score.utility, "keep", "protected_expert", 0)
        cycles = self.quarantine.observe(evidence.expert_id, score.utility, below)
        if below and cycles >= self.quarantine.required_cycles:
            return PruneDecision(
                evidence.expert_id,
                score.utility,
                "prune",
                f"utility_below_threshold_for_{cycles}_cycles",
                cycles,
            )
        if below:
            return PruneDecision(
                evidence.expert_id,
                score.utility,
                "quarantine",
                f"utility_below_threshold_cycle_{cycles}",
                cycles,
            )
        return PruneDecision(evidence.expert_id, score.utility, "keep", "utility_ok", cycles)

    def prune(
        self,
        expert_id: str,
        expert_index: int,
        decision: PruneDecision | None = None,
    ) -> PruneResult:
        started = time.perf_counter()
        if expert_index < 2:
            return PruneResult(False, expert_id, expert_index, reason="foundational_expert_protected")
        if decision is None:
            raise ValueError("An explicit PruneDecision is required; no implicit pruning")
        if decision.action != "prune":
            return PruneResult(False, expert_id, expert_index, reason=f"decision_is_{decision.action}")
        if self.manager is None:
            return PruneResult(False, expert_id, expert_index, reason="genome_manager_required_for_reversible_pruning")
        genome = self.manager.registry.get(expert_id)
        artifact = None
        for reference in genome.weights:
            if self.manager.artifacts.verify(reference):
                artifact = reference.path
                break
        if artifact is None:
            return PruneResult(False, expert_id, expert_index, reason="no_verified_archive_artifact")
        if genome.lifecycle_state in {GenomeState.ACTIVE, GenomeState.DEGRADED}:
            self.manager.transition(expert_id, GenomeState.ARCHIVED, reason="pruning")
        snapshot = self.adapter._snapshot()
        try:
            removed = self.adapter.remove_expert_all_layers(expert_index)
            if not removed:
                raise RuntimeError("adapter refused removal")
        except Exception as exc:  # noqa: BLE001
            self.adapter._rollback(snapshot)
            return PruneResult(
                False,
                expert_id,
                expert_index,
                archived_artifact=artifact,
                rolled_back=True,
                reason=f"prune_failed: {exc}",
                duration_seconds=time.perf_counter() - started,
            )
        self.quarantine.clear(expert_id)
        if self.events is not None:
            self.events.publish(
                EventType.EXPERT_PRUNED,
                actor="pruner",
                payload={"expert_id": expert_id, "expert_index": expert_index, "artifact": artifact},
            )
        return PruneResult(
            True,
            expert_id,
            expert_index,
            archived_artifact=artifact,
            reason="pruned_after_quarantine",
            duration_seconds=time.perf_counter() - started,
        )

    def restore(self, archived_expert_id: str, domain: str = "restored") -> dict[str, Any]:
        """Restore archived weights as a new appended expert (functional rollback).

        MoE routers are row-indexed.  Restoring at the original index would
        require renumbering every downstream index; this implementation appends
        the expert and records the index change in lineage, which is honest and
        reproducible.
        """
        if self.manager is None:
            raise RuntimeError("restore requires a genome manager")
        genome = self.manager.registry.get(archived_expert_id)
        if not genome.weights:
            raise ValueError("Archived genome has no weights")
        reference = genome.weights[0]
        state = self.manager.artifacts.load(reference)
        new_index = self.adapter.add_expert_all_layers()
        self._restore_state(state, new_index)
        new_genome = self.manager.register_creation(
            self.adapter,
            new_index,
            domain,
            parent_ids=[archived_expert_id],
            specialization={"restored_from": archived_expert_id},
        )
        if self.events is not None:
            self.events.publish(
                EventType.EXPERT_RESTORED,
                actor="pruner",
                payload={
                    "archived_expert_id": archived_expert_id,
                    "new_expert_id": new_genome.expert_id,
                    "new_index": new_index,
                },
            )
        return {"new_index": new_index, "genome_id": new_genome.expert_id, "index_changed": True}

    def _restore_state(self, state: dict[str, torch.Tensor], new_index: int) -> None:
        blocks = self.adapter.get_all_moe_blocks()
        for layer_idx, (_name, block) in enumerate(blocks):
            experts = cast(Any, block.experts)
            if isinstance(experts, nn.ModuleList):
                target = experts[new_index]
                for name, parameter in target.named_parameters():
                    key = f"layer_{layer_idx}.{name}"
                    with torch.no_grad():
                        parameter.copy_(state[key].to(parameter.device, parameter.dtype))
            elif hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
                with torch.no_grad():
                    experts.gate_up_proj.data[new_index].copy_(
                        state[f"layer_{layer_idx}.gate_up_proj"].to(
                            experts.gate_up_proj.device, experts.gate_up_proj.dtype
                        )
                    )
                    experts.down_proj.data[new_index].copy_(
                        state[f"layer_{layer_idx}.down_proj"].to(
                            experts.down_proj.device, experts.down_proj.dtype
                        )
                    )
            else:
                raise TypeError("Unsupported expert container")
