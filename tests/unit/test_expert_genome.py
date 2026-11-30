"""Expert Genome, lineage, artifacts and lifecycle enforcement."""

from __future__ import annotations

import os

import pytest

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.expert_genome import (
    ExpertArtifactStore,
    ExpertGenomeManager,
    GenomeRegistry,
    GenomeState,
    GenomeTransitionError,
    LineageError,
    LineageGraph,
)
from dynamic_moe_system.test_pipeline import MockMoEModel


def _manager(tmp_path):
    model = MockMoEModel(vocab_size=64, hidden_dim=16, num_experts=2)
    adapter = get_moe_adapter(model)
    new_index = adapter.add_expert_all_layers()
    manager = ExpertGenomeManager(
        GenomeRegistry(str(tmp_path / "genomes.json")),
        ExpertArtifactStore(str(tmp_path / "artifacts")),
    )
    genome = manager.register_creation(adapter, new_index, "code")
    return manager, adapter, genome


def test_genome_artifact_is_hashed_and_verified(tmp_path):
    manager, _adapter, genome = _manager(tmp_path)
    assert genome.weights and len(genome.weights[0].sha256) == 64
    assert manager.artifacts.verify(genome.weights[0])
    path = genome.weights[0].path
    with open(path, "r+b") as handle:
        handle.seek(0)
        handle.write(b"\x00")
    assert not manager.artifacts.verify(genome.weights[0])


def test_promotion_requires_passing_evaluation(tmp_path):
    manager, _adapter, genome = _manager(tmp_path)
    manager.transition(genome.expert_id, GenomeState.CANDIDATE, "candidate")
    with pytest.raises(GenomeTransitionError):
        manager.transition(genome.expert_id, GenomeState.APPROVED, "no eval")
    manager.record_evaluation(genome.expert_id, "dataset", "1", {"loss": 1.0}, passed=True)
    approved = manager.transition(genome.expert_id, GenomeState.APPROVED, "approved")
    assert approved.lifecycle_state is GenomeState.APPROVED
    active = manager.transition(genome.expert_id, GenomeState.ACTIVE, "serving")
    assert active.lifecycle_state is GenomeState.ACTIVE
    with pytest.raises(GenomeTransitionError):
        manager.transition(genome.expert_id, GenomeState.CREATED, "illegal")


def test_registry_persists_revisions_and_rollback(tmp_path):
    manager, _adapter, genome = _manager(tmp_path)
    manager.record_statistics(genome.expert_id, activation={"mean": 0.2})
    path = manager.registry.path
    assert os.path.exists(path)
    reloaded = GenomeRegistry(path).get(genome.expert_id)
    assert reloaded.activation_statistics["mean"] == 0.2
    revisions = manager.registry.revisions(genome.expert_id)
    assert revisions
    restored = manager.registry.rollback(genome.expert_id)
    assert restored.lifecycle_state is GenomeState.ROLLED_BACK


def test_lineage_detects_unknown_parents_and_cycles(tmp_path):
    manager, _adapter, genome = _manager(tmp_path)
    lineage = manager.lineage()
    assert genome.expert_id in lineage.roots()
    assert lineage.ancestors(genome.expert_id) == []
    from dynamic_moe_system.expert_genome.models import ExpertGenome

    with pytest.raises(LineageError):
        LineageGraph([ExpertGenome(expert_id="child", parent_ids=["missing"], generation=1)])
