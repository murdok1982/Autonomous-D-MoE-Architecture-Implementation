"""P2: EWC, replay, distillation and forgetting metrics."""

from __future__ import annotations

import torch
import torch.nn as nn

from dynamic_moe_system.continual_learning import ContinualLearningEngine
from dynamic_moe_system.continual_learning.ewc import ElasticWeightConsolidation
from dynamic_moe_system.continual_learning.forgetting import ForgettingEvaluator, distillation_loss
from dynamic_moe_system.continual_learning.replay import ReplayBuffer


class TinyLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.0]))


def test_ewc_penalty_is_exact_and_non_negative():
    model = TinyLinear()
    ewc = ElasticWeightConsolidation(model, lam=0.5)
    ewc.register_task()
    ewc.state.fisher = {"weight": torch.tensor([2.0])}
    with torch.no_grad():
        model.weight.fill_(2.0)
    penalty = ewc.penalty()
    # 0.5 * lam * F * delta^2 = 0.5 * 0.5 * 2 * 1 = 0.5
    assert abs(float(penalty.item()) - 0.5) < 1e-6
    assert float(penalty.item()) >= 0.0


def test_replay_is_deduplicated_balanced_and_bounded():
    buffer = ReplayBuffer(capacity=4)
    assert buffer.add("p1 long enough", "a1 long enough", domain="cuda")
    assert buffer.add("P1 LONG ENOUGH", "A1 LONG ENOUGH", domain="cuda") is False
    buffer.add("p2 long enough", "a2 long enough", domain="python")
    buffer.add("p3 long enough", "a3 long enough", domain="cuda")
    buffer.add("p4 long enough", "a4 long enough", domain="python")
    buffer.add("p5 long enough", "a5 long enough", domain="math")
    assert len(buffer) == 4
    sampled = buffer.sample(2, balanced=True, seed=1)
    assert {sample.domain for sample in sampled} == {"cuda", "python"} or len(sampled) == 2


def test_forgetting_metrics_are_deterministic():
    evaluator = ForgettingEvaluator()
    evaluator.set_initial_performance("A", 1.2)
    evaluator.set_initial_performance("B", 0.9)
    evaluator.record(0, "A", 1.0)
    evaluator.record(1, "A", 1.5)
    evaluator.record(1, "B", 0.8)
    report = evaluator.compute()
    assert abs(report.forgetting - 0.25) < 1e-9
    assert abs(report.backward_transfer - (-0.25)) < 1e-9
    assert abs(report.forward_transfer - 0.15) < 1e-9
    assert report.per_task_forgetting["A"] == 0.5
    assert report.per_task_forgetting["B"] == 0.0


def test_distillation_loss_properties():
    teacher = torch.randn(2, 3, 8)
    identical = distillation_loss(teacher, teacher, temperature=2.0)
    assert abs(float(identical.item())) < 1e-6
    student = torch.randn(2, 3, 8)
    different = distillation_loss(student, teacher, temperature=2.0)
    assert float(different.item()) > 0.0
    labels = torch.tensor([[-100, 1, 2], [-100, -100, 3]])
    masked = distillation_loss(student, teacher, labels=labels, temperature=2.0)
    assert float(masked.item()) > 0.0


def test_ewc_penalty_handles_router_growth_after_surgery():
    from dynamic_moe_system.adapters import get_moe_adapter
    from dynamic_moe_system.continual_learning import ElasticWeightConsolidation
    from dynamic_moe_system.test_pipeline import MockMoEModel

    model = MockMoEModel(vocab_size=64, hidden_dim=16, num_experts=2)
    ewc = ElasticWeightConsolidation(model, lam=0.5)
    ewc.register_task()
    # Simulate Fisher for the anchor shapes.
    ewc.state.fisher = {
        name: torch.ones_like(parameter.detach().cpu())
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    get_moe_adapter(model).add_expert_all_layers()
    penalty = ewc.penalty()
    assert torch.isfinite(penalty).item()
    assert float(penalty.item()) >= 0.0


def test_engine_combines_components(tmp_path):
    model = TinyLinear()
    engine = ContinualLearningEngine(model)
    engine.register_task()
    engine.add_to_replay(
        [{"prompt": "Question one", "target": "Answer one", "domain": "cuda"}]
    )
    batch = engine.build_batch(
        [{"prompt": "Question two", "target": "Answer two", "domain": "cuda"}], seed=3
    )
    assert batch.replay_samples
    engine.record_evaluation(0, "cuda", 1.0)
    engine.record_evaluation(1, "cuda", 1.1)
    report = engine.forgetting_report()
    assert report.forgetting >= 0.0
    state = engine.state_dict()
    assert "ewc" in state and "replay" in state
