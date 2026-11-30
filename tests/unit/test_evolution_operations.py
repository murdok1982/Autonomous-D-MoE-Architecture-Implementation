"""Evolution operations: mutation rollback, split gating, pruning quarantine, meta."""

from __future__ import annotations

from torch.utils.data import DataLoader

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.config import UtilityConfig
from dynamic_moe_system.evolution import (
    EvolutionEngine,
    ExpertMutator,
    ExpertPruner,
    ExpertSplitter,
    ExpertUtilityEvidence,
    ExpertUtilityScorer,
    MetaLearner,
    QuarantineManager,
)
from dynamic_moe_system.evolution.access import snapshot_expert
from dynamic_moe_system.expert_genome import ExpertArtifactStore, ExpertGenomeManager, GenomeRegistry
from dynamic_moe_system.telemetry_and_buffer import BufferDataset
from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer


def _setup(tmp_path, experts: int = 3):
    model = MockMoEModel(vocab_size=64, hidden_dim=16, num_experts=2)
    adapter = get_moe_adapter(model)
    for _ in range(experts - 2):
        adapter.add_expert_all_layers()
    tokenizer = MockTokenizer(64)
    samples = [{"prompt": f"question {i}", "answer": f"answer {i}"} for i in range(12)]
    dataset = BufferDataset(samples, tokenizer)
    loader = DataLoader(dataset, batch_size=3, collate_fn=lambda b: BufferDataset.collate_fn(b, pad_token_id=0))
    manager = ExpertGenomeManager(
        GenomeRegistry(str(tmp_path / "genomes.json")),
        ExpertArtifactStore(str(tmp_path / "artifacts")),
    )
    genome = manager.register_creation(adapter, experts - 1, "code")
    manager.record_evaluation(genome.expert_id, "probe", "1", {"loss": 1.0}, passed=True)
    return adapter, loader, manager, genome


def test_mutation_is_bounded_and_exactly_reversible(tmp_path):
    adapter, _loader, _manager, genome = _setup(tmp_path)
    before = snapshot_expert(adapter, 2)
    mutator = ExpertMutator(adapter, max_relative_delta=0.05)
    result = mutator.mutate(genome.expert_id, 2, "noise", strength=0.01, seed=1)
    assert result.applied
    assert 0.0 < result.max_relative_delta <= 0.05
    mutator.revert(result.mutation_id, 2)
    after = snapshot_expert(adapter, 2)
    assert all(torch_equal(before[key], after[key]) for key in before)


def torch_equal(a, b):
    import torch

    return torch.equal(a, b)


def test_mutation_above_limit_rolls_back(tmp_path):
    adapter, _loader, _manager, genome = _setup(tmp_path)
    mutator = ExpertMutator(adapter, max_relative_delta=0.001)
    result = mutator.mutate(genome.expert_id, 2, "scale", strength=0.5)
    assert not result.applied
    assert "relative_delta" in result.reason


def test_split_rejects_without_evidence_and_accepts_forced_candidate(tmp_path):
    adapter, loader, manager, genome = _setup(tmp_path)
    count = adapter.get_num_experts(0)
    splitter = ExpertSplitter(adapter, manager=manager, min_separation=0.99)
    rejected = splitter.split(2, "code", loader, lambda: 1.0, min_gain=0.0)
    assert not rejected.accepted
    assert adapter.get_num_experts(0) == count
    accepted = splitter.split(
        2,
        "code",
        loader,
        lambda: 1.0,
        parent_ids=[genome.expert_id],
        min_gain=-1.0,
        force_analysis=True,
    )
    assert accepted.accepted and accepted.new_index is not None
    assert accepted.genome_id is not None
    lineage = manager.lineage()
    assert genome.expert_id in lineage.ancestors(accepted.genome_id)


def test_prune_requires_quarantine_and_is_restorable(tmp_path):
    adapter, _loader, manager, genome = _setup(tmp_path)
    manager.record_evaluation(genome.expert_id, "probe", "1", {"loss": 1.0}, passed=True)
    for state in ("CANDIDATE", "APPROVED", "ACTIVE"):
        manager.transition(genome.expert_id, state, "setup")
    scorer = ExpertUtilityScorer(UtilityConfig(prune_threshold=0.9))
    pruner = ExpertPruner(
        adapter,
        scorer=scorer,
        quarantine=QuarantineManager(str(tmp_path / "quarantine.json"), required_cycles=2),
        manager=manager,
    )
    evidence = ExpertUtilityEvidence(expert_id=genome.expert_id, activation_frequency=0.0, resource_cost=1.0)
    assert pruner.decide(evidence).action == "quarantine"
    decision = pruner.decide(evidence)
    assert decision.action == "prune"
    result = pruner.prune(genome.expert_id, 2, decision)
    assert result.pruned
    assert adapter.get_num_experts(0) == 2
    restored = pruner.restore(genome.expert_id)
    assert restored["index_changed"] is True
    assert adapter.get_num_experts(0) == 3


def test_meta_learner_explores_then_exploits(tmp_path):
    learner = MetaLearner(str(tmp_path / "meta.json"), strategy="ucb", strategies=["create", "split", "prune"])
    assert learner.select() == "create"
    assert learner.select() == "split"
    assert learner.select() == "prune"
    learner.record("split", 1.0)
    learner.record("split", 1.0)
    learner.record("create", -1.0)
    learner.record("prune", -1.0)
    assert learner.select() == "split"
    assert learner.best().strategy == "split"


def test_evolution_reward_never_trades_quality_for_throughput():
    assert EvolutionEngine.composite_reward(1.0, 1.0, throughput_gain=10.0) <= 0.02
    assert EvolutionEngine.composite_reward(1.0, 0.5, throughput_gain=10.0) < -9.0
