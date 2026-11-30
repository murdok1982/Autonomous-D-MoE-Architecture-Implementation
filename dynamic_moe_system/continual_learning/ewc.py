"""Elastic Weight Consolidation (EWC) with exact diagonal Fisher estimates."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EWCState:
    parameter_names: list[str] = field(default_factory=list)
    star_parameters: dict[str, torch.Tensor] = field(default_factory=dict)
    fisher: dict[str, torch.Tensor] = field(default_factory=dict)
    tasks_seen: int = 0


class ElasticWeightConsolidation:
    """Diagonal EWC penalty ``lambda/2 * sum F_i (theta_i - theta*_i)^2``."""

    def __init__(self, model: nn.Module, lam: float = 0.4) -> None:
        self.model = model
        self.lam = float(lam)
        self.state = EWCState()

    def _named_trainable(self) -> list[tuple[str, nn.Parameter]]:
        return [(name, parameter) for name, parameter in self.model.named_parameters() if parameter.requires_grad]

    def register_task(self) -> None:
        """Snapshot current parameters as the anchor for future penalties."""
        self.state.star_parameters = {
            name: parameter.detach().cpu().clone() for name, parameter in self._named_trainable()
        }
        self.state.parameter_names = sorted(self.state.star_parameters)
        self.state.tasks_seen += 1

    def compute_fisher(
        self,
        batches: Iterable[dict[str, torch.Tensor]],
        device: torch.device | None = None,
    ) -> dict[str, torch.Tensor]:
        """Estimate diagonal Fisher information from target-token NLL."""
        device = device or next(self.model.parameters()).device
        parameters = self._named_trainable()
        fisher = {name: torch.zeros_like(parameter.detach().cpu()) for name, parameter in parameters}
        self.model.eval()
        used = 0
        for batch in batches:
            input_ids = batch["input_ids"].to(device)
            labels = batch.get("labels")
            if labels is None:
                labels = input_ids.clone()
            labels = labels.to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            self.model.zero_grad(set_to_none=True)
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            if int((shift_labels != -100).sum().item()) == 0:
                continue
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="sum",
            )
            gradients = torch.autograd.grad(loss, [p for _, p in parameters], allow_unused=True)
            for (name, _parameter), gradient in zip(parameters, gradients, strict=False):
                if gradient is None:
                    continue
                fisher[name] += gradient.detach().cpu().pow(2)
            used += 1
        if used:
            for name in fisher:
                fisher[name] /= float(used)
        self.state.fisher = fisher
        return fisher

    def penalty(self) -> torch.Tensor:
        if not self.state.fisher:
            return torch.zeros((), device=next(self.model.parameters()).device)
        total: torch.Tensor | None = None
        for name, parameter in self._named_trainable():
            if name not in self.state.fisher or name not in self.state.star_parameters:
                continue
            fisher = self.state.fisher[name].to(parameter.device)
            star = self.state.star_parameters[name].to(parameter.device)
            value: torch.Tensor = parameter
            # Structural surgery can grow a router/expert tensor.  EWC anchors
            # apply only to the overlapping prefix; new rows have no history and
            # must not be silently regularised against a wrong shape.
            if value.shape != star.shape:
                same_tail = value.dim() == star.dim() and tuple(value.shape[1:]) == tuple(star.shape[1:])
                if not same_tail or value.shape[0] < star.shape[0]:
                    continue
                slices = (slice(0, star.shape[0]),) + tuple(slice(None) for _ in range(value.dim() - 1))
                value = value[slices]
                fisher = fisher[: star.shape[0]]
            term = (fisher * (value - star).pow(2)).sum()
            total = term if total is None else total + term
        if total is None:
            return torch.zeros((), device=next(self.model.parameters()).device)
        return 0.5 * self.lam * total

    def merge_fisher(self, new_fisher: dict[str, torch.Tensor], decay: float = 0.9) -> dict[str, torch.Tensor]:
        """Online EWC: decay old Fisher and add the new task estimate."""
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must be in [0, 1]")
        merged: dict[str, torch.Tensor] = {}
        for name in set(self.state.fisher) | set(new_fisher):
            old = self.state.fisher.get(name)
            new = new_fisher.get(name)
            if old is None:
                merged[name] = new.clone()  # type: ignore[union-attr]
            elif new is None:
                merged[name] = old * decay
            else:
                merged[name] = old * decay + new
        self.state.fisher = merged
        return merged

    def state_dict(self) -> dict[str, Any]:
        return {
            "lam": self.lam,
            "tasks_seen": self.state.tasks_seen,
            "parameter_names": list(self.state.parameter_names),
            "star_parameters": {k: v.clone() for k, v in self.state.star_parameters.items()},
            "fisher": {k: v.clone() for k, v in self.state.fisher.items()},
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.lam = float(payload.get("lam", self.lam))
        self.state = EWCState(
            parameter_names=list(payload.get("parameter_names", [])),
            star_parameters={k: v.clone() for k, v in payload.get("star_parameters", {}).items()},
            fisher={k: v.clone() for k, v in payload.get("fisher", {}).items()},
            tasks_seen=int(payload.get("tasks_seen", 0)),
        )
