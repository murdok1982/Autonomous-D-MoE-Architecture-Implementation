"""Controlled, versioned and reversible expert mutations."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import torch

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.core.events import EventBus, EventType
from dynamic_moe_system.evolution.access import iter_all_layers, restore_expert, snapshot_expert


class MutationError(RuntimeError):
    pass


@dataclass
class MutationResult:
    mutation_id: str
    kind: str
    expert_id: str
    applied: bool
    max_relative_delta: float = 0.0
    tensors_changed: int = 0
    reason: str = ""
    cost_seconds: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mutation_id": self.mutation_id,
            "kind": self.kind,
            "expert_id": self.expert_id,
            "applied": self.applied,
            "max_relative_delta": self.max_relative_delta,
            "tensors_changed": self.tensors_changed,
            "reason": self.reason,
            "cost_seconds": self.cost_seconds,
            "metadata": dict(self.metadata),
        }


class ExpertMutator:
    """Applies weight/architecture-neutral mutations with exact rollback.

    Supported kinds:
    - ``scale``: multiplicative weight scaling.
    - ``noise``: additive Gaussian noise bounded by a relative delta.
    - ``dropout_sparsify``: zeroes the smallest-magnitude fraction.
    - ``router_bias``: reserved; rejected instead of silently ignored.
    """

    def __init__(
        self,
        adapter: MoEAdapter,
        events: EventBus | None = None,
        max_relative_delta: float = 0.1,
    ) -> None:
        self.adapter = adapter
        self.events = events
        self.max_relative_delta = max_relative_delta
        self._snapshots: dict[str, dict[str, torch.Tensor]] = {}

    def mutate(
        self,
        expert_id: str,
        expert_idx: int,
        kind: str,
        strength: float = 0.01,
        fraction: float = 0.01,
        seed: int | None = None,
        record_id: str | None = None,
    ) -> MutationResult:
        mutation_id = record_id or uuid.uuid4().hex
        if kind not in {"scale", "noise", "dropout_sparsify"}:
            raise MutationError(f"Unsupported mutation kind {kind!r}")
        if strength < 0 or not (0.0 <= fraction <= 1.0):
            raise MutationError("Invalid mutation strength/fraction")
        started = time.perf_counter()
        snapshot = snapshot_expert(self.adapter, expert_idx)
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(seed)
        max_relative = 0.0
        changed = 0
        for _layer, _name, tensor in iter_all_layers(self.adapter, expert_idx):
            original = tensor.detach().float().clone()
            norm = float(original.norm().item())
            with torch.no_grad():
                if kind == "scale":
                    tensor.mul_(1.0 + strength)
                elif kind == "noise":
                    noise = torch.randn(tensor.shape, generator=generator, dtype=torch.float32)
                    if norm > 0:
                        noise = noise * (strength * norm / (noise.norm() + 1e-9))
                    else:
                        noise.zero_()
                    tensor.add_(noise.to(device=tensor.device, dtype=tensor.dtype))
                else:
                    flat = tensor.detach().abs().reshape(-1)
                    count = max(1, int(flat.numel() * fraction))
                    threshold = torch.topk(flat, count, largest=False).values.max()
                    tensor.masked_fill_(tensor.abs() <= threshold, 0.0)
            delta = float((tensor.detach().float() - original).norm().item())
            relative = delta / (norm + 1e-9)
            max_relative = max(max_relative, relative)
            changed += 1
            if relative > self.max_relative_delta:
                restore_expert(self.adapter, expert_idx, snapshot)
                return MutationResult(
                    mutation_id=mutation_id,
                    kind=kind,
                    expert_id=expert_id,
                    applied=False,
                    max_relative_delta=relative,
                    tensors_changed=changed,
                    reason=f"relative_delta_exceeds_limit ({relative:.6f} > {self.max_relative_delta})",
                    cost_seconds=time.perf_counter() - started,
                )
        self._snapshots[mutation_id] = snapshot
        result = MutationResult(
            mutation_id=mutation_id,
            kind=kind,
            expert_id=expert_id,
            applied=True,
            max_relative_delta=max_relative,
            tensors_changed=changed,
            reason="applied",
            cost_seconds=time.perf_counter() - started,
            metadata={"strength": strength, "fraction": fraction, "seed": seed},
        )
        if self.events is not None:
            self.events.publish(
                EventType.EXPERT_MUTATED,
                actor="mutator",
                payload=result.to_dict(),
            )
        return result

    def revert(self, mutation_id: str, expert_idx: int) -> int:
        if mutation_id not in self._snapshots:
            raise MutationError(f"Unknown or already-reverted mutation {mutation_id}")
        snapshot = self._snapshots.pop(mutation_id)
        restored = restore_expert(self.adapter, expert_idx, snapshot)
        if self.events is not None:
            self.events.publish(
                EventType.EXPERT_RESTORED,
                actor="mutator",
                payload={"mutation_id": mutation_id, "expert_index": expert_idx, "tensors": restored},
            )
        return restored
