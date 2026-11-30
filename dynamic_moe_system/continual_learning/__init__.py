"""Continual-learning facade combining EWC, replay and distillation."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from dynamic_moe_system.config import ContinualConfig
from dynamic_moe_system.continual_learning.ewc import ElasticWeightConsolidation
from dynamic_moe_system.continual_learning.forgetting import (
    ForgettingEvaluator,
    ForgettingReport,
    distillation_loss,
)
from dynamic_moe_system.continual_learning.replay import ReplayBuffer, ReplaySample


@dataclass
class ContinualBatch:
    new_samples: list[dict[str, Any]]
    replay_samples: list[ReplaySample]

    def to_dicts(self) -> list[dict[str, Any]]:
        rows = list(self.new_samples)
        rows.extend(
            {
                "prompt": sample.prompt,
                "target": sample.target,
                "domain": sample.domain,
                "provenance": sample.provenance,
            }
            for sample in self.replay_samples
        )
        return rows


class ContinualLearningEngine:
    def __init__(self, model: nn.Module, config: ContinualConfig | None = None) -> None:
        self.model = model
        self.config = config or ContinualConfig()
        self.ewc = ElasticWeightConsolidation(model, lam=self.config.ewc_lambda)
        self.replay = ReplayBuffer(capacity=self.config.replay_capacity)
        self.forgetting = ForgettingEvaluator()

    def register_task(self, fisher_batches: Iterable[dict[str, torch.Tensor]] | None = None) -> None:
        self.ewc.register_task()
        if fisher_batches is not None:
            self.ewc.compute_fisher(fisher_batches)

    def build_batch(
        self,
        new_samples: list[dict[str, Any]],
        seed: int | None = None,
    ) -> ContinualBatch:
        replay_count = int(len(new_samples) * self.config.replay_ratio)
        if replay_count <= 0 and len(self.replay) > 0:
            replay_count = 1
        replay = self.replay.sample(replay_count, balanced=True, seed=seed)
        return ContinualBatch(new_samples=list(new_samples), replay_samples=replay)

    def add_to_replay(self, samples: Iterable[dict[str, Any]]) -> int:
        return self.replay.add_many(samples)

    def penalty(self) -> torch.Tensor:
        return self.ewc.penalty()

    @staticmethod
    def distill(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: float = 2.0,
    ) -> torch.Tensor:
        return distillation_loss(student_logits, teacher_logits, labels=labels, temperature=temperature)

    def record_evaluation(self, after_task_index: int, task: str, loss: float) -> None:
        self.forgetting.record(after_task_index, task, loss)

    def forgetting_report(self) -> ForgettingReport:
        return self.forgetting.compute()

    def state_dict(self) -> dict[str, Any]:
        return {
            "ewc": self.ewc.state_dict(),
            "replay": self.replay.to_dicts(),
            "config": self.config.__dict__,
        }
