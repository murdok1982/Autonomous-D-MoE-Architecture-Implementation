"""High-level genome manager: artifacts, genealogy, lifecycle and audit."""

from __future__ import annotations

import uuid
from typing import Any

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.core.events import EventBus, EventType
from dynamic_moe_system.expert_genome.artifacts import ExpertArtifactStore
from dynamic_moe_system.expert_genome.lineage import LineageGraph
from dynamic_moe_system.expert_genome.models import (
    EvaluationRecord,
    ExpertGenome,
    GenomeState,
    GenomeTransitionError,
    MutationRecord,
    utc_now,
)
from dynamic_moe_system.expert_genome.registry import GenomeRegistry


class ExpertGenomeManager:
    def __init__(
        self,
        registry: GenomeRegistry,
        artifacts: ExpertArtifactStore,
        events: EventBus | None = None,
    ) -> None:
        self.registry = registry
        self.artifacts = artifacts
        self.events = events

    # Creation -------------------------------------------------------------
    def register_creation(
        self,
        adapter: MoEAdapter,
        expert_index: int,
        domain: str,
        parent_ids: list[str] | None = None,
        specialization: dict[str, Any] | None = None,
        dataset_provenance: dict[str, Any] | None = None,
        architecture: dict[str, Any] | None = None,
    ) -> ExpertGenome:
        parents = list(parent_ids or [])
        generation = 0
        if parents:
            generation = max(self.registry.get(parent).generation for parent in parents) + 1
        expert_id = f"expert:{domain}:{expert_index}:{uuid.uuid4().hex[:12]}"
        reference = self.artifacts.save_expert(
            expert_id,
            adapter,
            expert_index,
            metadata={"domain": domain, "parents": parents},
        )
        layers = [
            {
                "name": name,
                "num_experts": adapter.get_num_experts(layer_idx),
                "router": type(adapter.get_router(layer_idx)).__name__,
            }
            for layer_idx, (name, _block) in enumerate(adapter.get_all_moe_blocks())
        ]
        genome = ExpertGenome(
            expert_id=expert_id,
            parent_ids=parents,
            generation=generation,
            domain=domain,
            architecture=architecture or {"layers": layers, "expert_index": expert_index},
            specialization=specialization or {},
            weights=[reference],
            dataset_provenance=dataset_provenance or {},
            lifecycle_state=GenomeState.CREATED,
            state_history=[{"state": GenomeState.CREATED.value, "at": utc_now(), "reason": "factory"}],
        )
        self.registry.register(genome)
        if self.events is not None:
            self.events.publish(
                EventType.GENOME_REGISTERED,
                actor="genome_manager",
                payload={
                    "expert_id": expert_id,
                    "domain": domain,
                    "generation": generation,
                    "parents": parents,
                    "artifact_sha256": reference.sha256,
                },
            )
        return genome

    # Lifecycle ------------------------------------------------------------
    def _assert_promotable(self, genome: ExpertGenome) -> None:
        if not genome.weights:
            raise GenomeTransitionError("Genome has no weight artifact")
        for reference in genome.weights:
            if not self.artifacts.verify(reference):
                raise GenomeTransitionError(f"Artifact integrity failed for {reference.path}")
        evaluation = genome.latest_evaluation()
        if evaluation is None or not evaluation.passed:
            raise GenomeTransitionError(
                "Genome cannot be APPROVED/ACTIVE without a passing recorded evaluation"
            )

    def transition(self, expert_id: str, state: GenomeState | str, reason: str = "") -> ExpertGenome:
        target = GenomeState(state)
        genome = self.registry.get(expert_id)
        if target in {GenomeState.APPROVED, GenomeState.ACTIVE, GenomeState.SHADOW_VALIDATION}:
            if not genome.weights:
                raise GenomeTransitionError("Genome has no weight artifact")
            for reference in genome.weights:
                if not self.artifacts.verify(reference):
                    raise GenomeTransitionError(f"Artifact integrity failed for {reference.path}")
            # APPROVED/ACTIVE additionally require a passing evaluation.
            if target is not GenomeState.SHADOW_VALIDATION:
                self._assert_promotable(genome)
        updated = self.registry.transition(expert_id, target, reason=reason)
        if target in {GenomeState.ROLLED_BACK, GenomeState.ARCHIVED}:
            pass
        if self.events is not None:
            self.events.publish(
                EventType.GENOME_TRANSITION,
                actor="genome_manager",
                payload={"expert_id": expert_id, "state": target.value, "reason": reason},
            )
        return updated

    # Evidence -------------------------------------------------------------
    def record_evaluation(
        self,
        expert_id: str,
        dataset_id: str,
        dataset_version: str,
        metrics: dict[str, float],
        passed: bool,
        split: str = "validation",
        notes: list[str] | None = None,
    ) -> ExpertGenome:
        genome = self.registry.get(expert_id)
        genome.evaluation_history.append(
            EvaluationRecord(
                evaluation_id=uuid.uuid4().hex,
                dataset_id=dataset_id,
                dataset_version=dataset_version,
                split=split,  # type: ignore[arg-type]
                metrics=metrics,
                passed=passed,
                notes=list(notes or []),
            )
        )
        return self.registry.put(genome, reason="evaluation")

    def record_mutation(
        self,
        expert_id: str,
        kind: str,
        reason: str,
        parameters: dict[str, Any] | None = None,
        cost: dict[str, float] | None = None,
        result: str = "applied",
    ) -> tuple[ExpertGenome, MutationRecord]:
        genome = self.registry.get(expert_id)
        record = MutationRecord(
            mutation_id=uuid.uuid4().hex,
            kind=kind,
            reason=reason,
            parameters=parameters or {},
            cost=cost or {},
            result=result,
        )
        genome.mutations.append(record)
        updated = self.registry.put(genome, reason=f"mutation:{kind}")
        if self.events is not None:
            self.events.publish(
                EventType.EXPERT_MUTATED,
                actor="evolution",
                payload={
                    "expert_id": expert_id,
                    "mutation_id": record.mutation_id,
                    "kind": kind,
                    "result": result,
                },
            )
        return updated, record

    def mark_mutation_reverted(self, expert_id: str, mutation_id: str) -> ExpertGenome:
        genome = self.registry.get(expert_id)
        for mutation in genome.mutations:
            if mutation.mutation_id == mutation_id:
                mutation.reverted = True
                mutation.result = "reverted"
                break
        else:
            raise KeyError(f"Unknown mutation {mutation_id}")
        return self.registry.put(genome, reason=f"mutation_reverted:{mutation_id}")

    def refresh_artifact(
        self,
        expert_id: str,
        adapter: MoEAdapter,
        expert_index: int,
        reason: str = "weights_changed",
    ) -> ExpertGenome:
        """Persist a new content-addressed version after a weight change.

        Artifacts are append-only references; the previous version remains
        recoverable because its file name includes the genome version.
        """
        genome = self.registry.get(expert_id)
        reference = self.artifacts.save_expert(
            f"{expert_id}.v{genome.version + 1}",
            adapter,
            expert_index,
            metadata={"expert_id": expert_id, "reason": reason, "version": genome.version + 1},
        )
        genome.weights.append(reference)
        return self.registry.put(genome, reason=f"artifact:{reason}")

    def record_statistics(
        self,
        expert_id: str,
        activation: dict[str, float] | None = None,
        routing: dict[str, float] | None = None,
        cost: dict[str, float] | None = None,
    ) -> ExpertGenome:
        genome = self.registry.get(expert_id)
        if activation:
            genome.activation_statistics.update(activation)
        if routing:
            genome.routing_statistics.update(routing)
        if cost:
            genome.computational_cost.update(cost)
        return self.registry.put(genome, reason="statistics")

    # Genealogy ------------------------------------------------------------
    def lineage(self) -> LineageGraph:
        return LineageGraph(self.registry.list())

    def children_of(self, expert_id: str) -> list[str]:
        return sorted(
            genome.expert_id for genome in self.registry.list() if expert_id in genome.parent_ids
        )

    def serving_genomes(self) -> list[ExpertGenome]:
        return [
            genome
            for genome in self.registry.list()
            if genome.lifecycle_state in {GenomeState.ACTIVE, GenomeState.DEGRADED}
        ]

    def to_snapshot(self) -> dict[str, Any]:
        genomes = self.registry.list()
        return {
            "total": len(genomes),
            "by_state": {
                state.value: sum(1 for genome in genomes if genome.lifecycle_state is state)
                for state in GenomeState
            },
            "lineage": self.lineage().to_dict(),
            "experts": [genome.to_dict() for genome in genomes],
        }
