"""Integrated continual-learning engine.

Techniques are individually switchable and measurable.  The engine is wired into
:class:`AutonomousTrainer`; it is not a standalone collection of utilities.

Implemented techniques:
- Online diagonal EWC (anchor + Fisher penalty, decayed across tasks).
- Domain-balanced experience replay.
- Knowledge distillation / Learning without Forgetting (teacher snapshot).
- Diagonal importance gradient projection (documented approximation, not GPM).
- Task-boundary and distribution-drift detectors.
"""

from __future__ import annotations

import copy
import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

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
                "answer": sample.target,
                "domain": sample.domain,
                "provenance": sample.provenance,
            }
            for sample in self.replay_samples
        )
        return rows


@dataclass
class TaskBoundary:
    boundary: bool
    reason: str
    loss: float
    previous_mean: float | None
    detector: str = "ewma_loss"


class TaskBoundaryDetector:
    """Detect a task boundary from a sustained loss-distribution shift."""

    def __init__(self, threshold: float = 0.3, window: int = 4) -> None:
        self.threshold = threshold
        self.window = window
        self._losses: deque[float] = deque(maxlen=window)
        self._baseline: float | None = None

    def update(self, loss: float) -> TaskBoundary:
        if not math.isfinite(loss):
            return TaskBoundary(False, "non_finite_loss", loss, self._baseline)
        baseline = self._baseline
        if baseline is None:
            self._losses.append(loss)
            if len(self._losses) >= self.window:
                self._baseline = sum(self._losses) / len(self._losses)
            return TaskBoundary(False, "warming_up", loss, baseline)
        relative = abs(loss - baseline) / (abs(baseline) + 1e-9)
        boundary = relative >= self.threshold
        reason = "distribution_shift" if boundary else "stable"
        if not boundary:
            self._losses.append(loss)
            self._baseline = sum(self._losses) / len(self._losses)
        return TaskBoundary(boundary, reason, loss, baseline)

    def reset(self, baseline: float | None = None) -> None:
        self._losses.clear()
        self._baseline = baseline


class DriftDetector:
    """Cosine drift detector over running feature/activation means."""

    def __init__(self, threshold: float = 0.25) -> None:
        self.threshold = threshold
        self._reference: torch.Tensor | None = None

    def update(self, features: torch.Tensor) -> bool:
        vector = features.detach().float().reshape(-1)
        if vector.numel() == 0:
            return False
        vector = vector / (vector.norm() + 1e-9)
        if self._reference is None:
            self._reference = vector.clone()
            return False
        similarity = float(torch.dot(self._reference, vector).clamp(-1.0, 1.0).item())
        drift = 1.0 - similarity
        if drift >= self.threshold:
            return True
        self._reference = 0.9 * self._reference + 0.1 * vector
        self._reference = self._reference / (self._reference.norm() + 1e-9)
        return False


def project_gradients(
    parameters: Iterable[nn.Parameter],
    fisher: dict[str, torch.Tensor],
    named_parameters: Iterable[tuple[str, nn.Parameter]] | None = None,
    strength: float = 1.0,
) -> int:
    """Attenuate gradients along parameters with high historical importance.

    This is a **diagonal** approximation to gradient projection: it is cheap and
    auditable, but it is not full orthogonal Gradient Projection Memory.  The
    limitation is explicit in the scientific report.
    """
    pairs = list(named_parameters) if named_parameters is not None else [
        (name, parameter) for name, parameter in parameters if hasattr(parameter, "grad")  # type: ignore[union-attr]
    ]
    touched = 0
    for name, parameter in pairs:
        if parameter.grad is None or name not in fisher:
            continue
        importance = fisher[name].to(parameter.grad.device).float()
        maximum = importance.max()
        if float(maximum.item()) <= 0.0:
            continue
        normalized = importance / maximum
        parameter.grad.mul_(1.0 - strength * normalized.clamp(0.0, 1.0))
        touched += 1
    return touched


class ContinualLearningEngine:
    def __init__(self, model: nn.Module, config: ContinualConfig | None = None) -> None:
        self.model = model
        self.config = config or ContinualConfig()
        self.ewc = ElasticWeightConsolidation(model, lam=self.config.ewc_lambda)
        self.replay = ReplayBuffer(capacity=self.config.replay_capacity)
        self.forgetting = ForgettingEvaluator()
        self.boundary_detector = TaskBoundaryDetector(threshold=self.config.task_boundary_threshold)
        self.drift_detector = DriftDetector(threshold=self.config.drift_threshold)
        self._teacher_model: nn.Module | None = None
        self._task_index = 0
        self.technique_usage: dict[str, int] = {
            "ewc": 0,
            "replay": 0,
            "distillation": 0,
            "lwf": 0,
            "gradient_projection": 0,
        }

    # Task lifecycle -------------------------------------------------------
    def prepare_task(
        self,
        samples: Iterable[dict[str, Any]] | None = None,
        fisher_batches: Iterable[dict[str, torch.Tensor]] | None = None,
    ) -> None:
        """Register an EWC anchor, add replay samples and estimate Fisher."""
        self.ewc.register_task()
        if samples:
            self.replay.add_many(samples)
        if self.config.enable_ewc and fisher_batches is not None:
            fisher = self.ewc.compute_fisher(fisher_batches)
            if self._task_index > 0:
                self.ewc.merge_fisher(fisher, decay=self.config.online_ewc_decay)
        self._task_index += 1

    def register_task(
        self,
        fisher_batches: Iterable[dict[str, torch.Tensor]] | None = None,
        samples: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        """Backwards-compatible alias for :meth:`prepare_task`."""
        self.prepare_task(samples=samples, fisher_batches=fisher_batches)

    def snapshot_teacher(self) -> nn.Module:
        """Frozen pre-update copy used for LwF/distillation."""
        self._teacher_model = copy.deepcopy(self.model)
        self._teacher_model.eval()
        for parameter in self._teacher_model.parameters():
            parameter.requires_grad = False
        return self._teacher_model

    def clear_teacher(self) -> None:
        self._teacher_model = None

    def build_batch(self, new_samples: list[dict[str, Any]], seed: int | None = None) -> ContinualBatch:
        if not self.config.enable_replay:
            return ContinualBatch(new_samples=list(new_samples), replay_samples=[])
        replay_count = int(len(new_samples) * self.config.replay_ratio)
        if replay_count <= 0 and len(self.replay) > 0:
            replay_count = 1
        replay = self.replay.sample(replay_count, balanced=True, seed=seed)
        if replay:
            self.technique_usage["replay"] += len(replay)
        return ContinualBatch(new_samples=list(new_samples), replay_samples=replay)

    def augment_experiences(self, new_samples: list[dict[str, Any]], seed: int | None = None) -> list[dict[str, Any]]:
        batch = self.build_batch(new_samples, seed=seed)
        merged = list(batch.new_samples) + [
            {"prompt": sample.prompt, "answer": sample.target, "domain": sample.domain, "provenance": sample.provenance}
            for sample in batch.replay_samples
        ]
        return merged

    def add_to_replay(self, samples: Iterable[dict[str, Any]]) -> int:
        return self.replay.add_many(samples)

    def update_online_after_training(
        self,
        fisher_loader: Iterable[dict[str, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        """Estimate Fisher on the just-trained task and merge it online."""
        if not self.config.enable_ewc:
            return self.ewc.state.fisher
        previous = {name: tensor.clone() for name, tensor in self.ewc.state.fisher.items()}
        new_fisher = self.ewc.compute_fisher(fisher_loader)
        decay = self.config.online_ewc_decay
        merged: dict[str, torch.Tensor] = {}
        for name in set(previous) | set(new_fisher):
            old = previous.get(name)
            new = new_fisher.get(name)
            if old is None:
                merged[name] = new.clone()  # type: ignore[union-attr]
            elif new is None:
                merged[name] = old * decay
            else:
                merged[name] = old * decay + new
        self.ewc.state.fisher = merged
        return merged

    def penalty(self) -> torch.Tensor:
        if not self.config.enable_ewc:
            return torch.zeros((), device=next(self.model.parameters()).device)
        return self.ewc.penalty()

    # Loss composition -----------------------------------------------------
    def auxiliary_loss(
        self,
        student_logits: torch.Tensor,
        labels: torch.Tensor | None,
        teacher_logits: torch.Tensor | None = None,
        lm_loss: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the regularisation term added to the language-model loss."""
        device = student_logits.device
        total = torch.zeros((), device=device, dtype=student_logits.dtype)
        if teacher_logits is not None and (self.config.enable_lwf or self.config.enable_distillation):
            kd = distillation_loss(
                student_logits,
                teacher_logits,
                labels=labels,
                temperature=self.config.distillation_temperature,
            )
            total = total + self.config.distillation_alpha * kd
            self.technique_usage["lwf" if self.config.enable_lwf else "distillation"] += 1
        if self.config.enable_ewc:
            penalty = self.penalty()
            if float(penalty.item()) > 0.0:
                total = total + penalty
                self.technique_usage["ewc"] += 1
        return total

    @staticmethod
    def distill(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        labels: torch.Tensor | None = None,
        temperature: float = 2.0,
    ) -> torch.Tensor:
        return distillation_loss(student_logits, teacher_logits, labels=labels, temperature=temperature)

    def apply_gradient_projection(self) -> int:
        if not self.config.enable_gradient_projection:
            return 0
        named = [(name, parameter) for name, parameter in self.model.named_parameters() if parameter.requires_grad]
        touched = project_gradients(
            [parameter for _, parameter in named],
            self.ewc.state.fisher,
            named_parameters=named,
            strength=self.config.gradient_projection_strength,
        )
        if touched:
            self.technique_usage["gradient_projection"] += 1
        return touched

    # Evaluation -----------------------------------------------------------
    def evaluate_task(self, loader: Iterable[dict[str, torch.Tensor]], device: torch.device | None = None) -> float:
        """Token-weighted NLL for one task loader."""
        device = device or next(self.model.parameters()).device
        self.model.eval()
        total_nll = 0.0
        total_tokens = 0
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                labels = batch["labels"].to(device)
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                count = int((shift_labels != -100).sum().item())
                if count == 0:
                    continue
                nll = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll += float(nll.item())
                total_tokens += count
        return total_nll / total_tokens if total_tokens else float("nan")

    def record_evaluation(self, after_task_index: int, task: str, loss: float) -> None:
        self.forgetting.record(after_task_index, task, loss)

    def evaluate_retention(
        self,
        task_loaders: dict[str, Iterable[dict[str, torch.Tensor]]],
        task_index: int | None = None,
    ) -> dict[str, float]:
        index = self._task_index if task_index is None else task_index
        losses = {}
        for task, loader in task_loaders.items():
            loss = self.evaluate_task(loader)
            self.record_evaluation(index, task, loss)
            losses[task] = loss
        return losses

    def forgetting_report(self) -> ForgettingReport:
        return self.forgetting.compute()

    def detect_boundary(self, loss: float) -> TaskBoundary:
        return self.boundary_detector.update(loss)

    def detect_drift(self, features: torch.Tensor) -> bool:
        return self.drift_detector.update(features)

    # Persistence ----------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        return {
            "ewc": self.ewc.state_dict(),
            "replay": self.replay.to_dicts(),
            "config": self.config.model_dump(mode="json"),
            "technique_usage": dict(self.technique_usage),
            "task_index": self._task_index,
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if "ewc" in payload:
            self.ewc.load_state_dict(payload["ewc"])
        self.replay.clear()
        self.replay.add_many(payload.get("replay", []))
        if "config" in payload:
            self.config = ContinualConfig.model_validate(payload["config"])
        self.technique_usage.update(payload.get("technique_usage", {}))
        self._task_index = int(payload.get("task_index", 0))


__all__ = [
    "ContinualBatch",
    "ContinualLearningEngine",
    "DriftDetector",
    "ReplaySample",
    "TaskBoundary",
    "TaskBoundaryDetector",
    "project_gradients",
]
