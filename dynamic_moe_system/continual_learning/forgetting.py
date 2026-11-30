"""Knowledge distillation and forgetting metrics."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor | None = None,
    temperature: float = 2.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Token-weighted KL distillation loss.

    Shapes are ``[batch, seq, vocab]``.  If labels are given, prompt positions
    (``ignore_index``) are excluded.
    """
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"Logit shape mismatch: student {tuple(student_logits.shape)} vs teacher {tuple(teacher_logits.shape)}"
        )
    temperature = float(temperature)
    if temperature <= 0:
        raise ValueError("temperature must be positive")

    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
    per_token = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)

    if labels is not None:
        if labels.shape != per_token.shape:
            raise ValueError("labels shape must match logits without the vocabulary dimension")
        mask = labels != ignore_index
        if int(mask.sum().item()) == 0:
            return torch.zeros((), device=student_logits.device, dtype=student_logits.dtype)
        return per_token[mask].mean() * (temperature ** 2)
    return per_token.mean() * (temperature ** 2)


@dataclass
class ForgettingReport:
    forgetting: float
    backward_transfer: float
    forward_transfer: float | None
    per_task_forgetting: dict[str, float] = field(default_factory=dict)
    per_task_backward_transfer: dict[str, float] = field(default_factory=dict)
    tasks: list[str] = field(default_factory=list)
    evaluations: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "forgetting": round(self.forgetting, 6),
            "backward_transfer": round(self.backward_transfer, 6),
            "forward_transfer": None if self.forward_transfer is None else round(self.forward_transfer, 6),
            "per_task_forgetting": {k: round(v, 6) for k, v in self.per_task_forgetting.items()},
            "per_task_backward_transfer": {k: round(v, 6) for k, v in self.per_task_backward_transfer.items()},
            "tasks": list(self.tasks),
            "evaluations": self.evaluations,
            "metric_convention": "loss (lower is better)",
        }


class ForgettingEvaluator:
    """Track task loss across sequential updates.

    All metrics assume a *loss* (lower is better).  Do not mix accuracy into the
    same matrix.
    """

    def __init__(self) -> None:
        self._matrix: dict[str, dict[int, float]] = {}
        self._initial: dict[str, float] = {}

    def set_initial_performance(self, task: str, loss: float) -> None:
        """Performance before training on the task (zero-shot baseline)."""
        self._initial[task] = float(loss)

    def record(self, after_task_index: int, task: str, loss: float) -> None:
        if loss != loss:  # NaN
            raise ValueError("Cannot record NaN loss.")
        self._matrix.setdefault(task, {})[int(after_task_index)] = float(loss)

    def tasks(self) -> list[str]:
        return sorted(self._matrix)

    def compute(self) -> ForgettingReport:
        tasks = self.tasks()
        if not tasks:
            return ForgettingReport(0.0, 0.0, None)
        all_rows = sorted({row for values in self._matrix.values() for row in values})
        all_rows[-1] if all_rows else 0

        per_forgetting: dict[str, float] = {}
        per_bwt: dict[str, float] = {}
        for task in tasks:
            values = self._matrix[task]
            rows = sorted(values)
            final_value = values[rows[-1]]
            previous = [values[row] for row in rows[:-1]]
            # Loss convention: forgetting is positive when the final loss is
            # worse than the best previous evaluation.
            per_forgetting[task] = max(0.0, final_value - (min(previous) if previous else final_value))
            first_value = values[rows[0]]
            # Positive BWT means the loss decreased after later tasks.
            per_bwt[task] = first_value - final_value

        forgetting = sum(per_forgetting.values()) / len(per_forgetting)
        bwt = sum(per_bwt.values()) / len(per_bwt)

        forward: float | None = None
        fwt_values = [
            self._initial[task] - self._matrix[task][min(self._matrix[task])]
            for task in tasks
            if task in self._initial and self._matrix[task]
        ]
        if fwt_values:
            forward = sum(fwt_values) / len(fwt_values)

        return ForgettingReport(
            forgetting=forgetting,
            backward_transfer=bwt,
            forward_transfer=forward,
            per_task_forgetting=per_forgetting,
            per_task_backward_transfer=per_bwt,
            tasks=tasks,
            evaluations=sum(len(values) for values in self._matrix.values()),
        )
