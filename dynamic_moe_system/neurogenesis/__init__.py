"""Controlled dynamic expert neurogenesis.

Experts are not created for every anomalous input.  Creation requires a
configurable score, a minimum amount of evidence, consecutive observations
(hysteresis) and available capacity.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.config import NeurogenesisConfig


@dataclass
class NoveltyObservation:
    score: float
    evidence_count: int = 1
    domain: str = "general"
    perplexity: float | None = None
    router_entropy: float | None = None
    confidence: float | None = None
    user_feedback: bool | None = None


@dataclass
class NeurogenesisVerdict:
    create_expert: bool
    score: float
    streak: int
    reason: str
    current_experts: int
    capacity_left: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SpecializationAnalyzer:
    def __init__(self, config: NeurogenesisConfig | None = None) -> None:
        self.config = config or NeurogenesisConfig()
        self._streaks: dict[str, int] = {}

    def observe(
        self,
        observation: NoveltyObservation,
        current_experts: int,
        max_experts: int | None = None,
    ) -> NeurogenesisVerdict:
        limit = max_experts if max_experts is not None else self.config.max_experts
        capacity_left = max(0, limit - current_experts)
        domain = observation.domain
        score = float(observation.score)

        if observation.user_feedback is False:
            score = max(score, 1.0)

        if score >= self.config.create_threshold and observation.evidence_count >= self.config.min_evidence:
            self._streaks[domain] = self._streaks.get(domain, 0) + 1
        elif score < self.config.retire_threshold:
            self._streaks[domain] = 0
        else:
            # Neutral band preserves hysteresis without adding evidence.
            self._streaks.setdefault(domain, 0)

        streak = self._streaks[domain]
        if capacity_left <= 0:
            return NeurogenesisVerdict(False, score, streak, "capacity_exhausted", current_experts, 0)
        if observation.evidence_count < self.config.min_evidence:
            return NeurogenesisVerdict(False, score, streak, "insufficient_evidence", current_experts, capacity_left)
        if streak < self.config.patience:
            return NeurogenesisVerdict(False, score, streak, "hysteresis_not_reached", current_experts, capacity_left)
        self._streaks[domain] = 0
        return NeurogenesisVerdict(True, score, streak, "specialization_confirmed", current_experts, capacity_left)

    def reset(self, domain: str | None = None) -> None:
        if domain is None:
            self._streaks.clear()
        else:
            self._streaks.pop(domain, None)


@dataclass
class ExpertRecord:
    expert_id: str
    domain: str
    layer: int
    index: int
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    state: str = "CREATED"
    checkpoint: str | None = None
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExpertRegistry:
    """JSON-persisted registry with a hard global expert ceiling."""

    def __init__(self, path: str, max_total: int = 24) -> None:
        self.path = os.path.abspath(path)
        self.max_total = max_total
        self.records: dict[str, ExpertRecord] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as handle:
            payload = json.load(handle)
        for item in payload.get("experts", []):
            record = ExpertRecord(**item)
            self.records[record.expert_id] = record

    def save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        payload = {"schema_version": 1, "experts": [r.to_dict() for r in self.records.values()]}
        temp = self.path + ".tmp"
        with open(temp, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(temp, self.path)

    def register(self, record: ExpertRecord) -> None:
        if len(self.records) >= self.max_total and record.expert_id not in self.records:
            raise ValueError(f"Expert registry reached max_total={self.max_total}")
        self.records[record.expert_id] = record
        self.save()

    def update_state(self, expert_id: str, state: str, checkpoint: str | None = None) -> None:
        record = self.records[expert_id]
        record.state = state
        if checkpoint is not None:
            record.checkpoint = checkpoint
        self.save()

    def by_domain(self, domain: str) -> list[ExpertRecord]:
        return [r for r in self.records.values() if r.domain == domain]

    def active_count(self) -> int:
        # Count every non-retired expert; capacity must include INITIALIZED and
        # TRAINING experts, otherwise concurrent creation can exceed the limit.
        return sum(1 for r in self.records.values() if r.state != "RETIRED")


class ExpertInitializer:
    """Initialisation strategies for newly created experts."""

    @staticmethod
    def strategy_name(name: str) -> str:
        if name not in {"fresh", "clone_base_with_noise"}:
            raise ValueError(f"Unknown initializer strategy: {name}")
        return name

    @staticmethod
    def initialize(
        adapter: MoEAdapter,
        layer_idx: int,
        expert_idx: int,
        strategy: str = "fresh",
        noise_std: float = 0.01,
        seed: int | None = None,
    ) -> None:
        ExpertInitializer.strategy_name(strategy)
        if strategy == "fresh":
            return
        generator = torch.Generator(device="cpu")
        if seed is not None:
            generator.manual_seed(seed)
        block = adapter.get_all_moe_blocks()[layer_idx][1]
        experts = block.experts
        if isinstance(experts, nn.ModuleList):
            source = experts[0]
            target = experts[expert_idx]
            for source_param, target_param in zip(source.parameters(), target.parameters(), strict=False):
                noise = torch.randn(
                    target_param.shape, generator=generator, dtype=target_param.dtype
                ) * noise_std
                with torch.no_grad():
                    target_param.copy_(source_param.detach() + noise.to(target_param.device))
        elif hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            with torch.no_grad():
                for tensor in (experts.gate_up_proj, experts.down_proj):
                    source = tensor.data[0]
                    noise = torch.randn(source.shape, generator=generator, dtype=source.dtype) * noise_std
                    tensor.data[expert_idx].copy_(source + noise.to(tensor.device))


@dataclass
class ExpertCreationResult:
    created: bool
    expert_index: int | None = None
    expert_id: str | None = None
    verdict: NeurogenesisVerdict | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.verdict is not None:
            payload["verdict"] = self.verdict.to_dict()
        return payload


class ExpertFactory:
    def __init__(self, registry: ExpertRegistry, initializer: str = "fresh") -> None:
        self.registry = registry
        self.initializer = ExpertInitializer.strategy_name(initializer)

    def create(
        self,
        adapter: MoEAdapter,
        domain: str,
        layer_idx: int = 0,
        seed: int | None = None,
    ) -> ExpertCreationResult:
        adapter.get_num_experts(layer_idx)
        if self.registry.active_count() >= self.registry.max_total:
            return ExpertCreationResult(False, error="registry_capacity_exhausted")
        try:
            index = adapter.add_expert_all_layers()
            ExpertInitializer.initialize(
                adapter, layer_idx, index, strategy=self.initializer, seed=seed
            )
        except Exception as exc:  # noqa: BLE001
            return ExpertCreationResult(False, error=str(exc))
        expert_id = f"{domain}:{index}:{int(time.time() * 1000)}"
        self.registry.register(
            ExpertRecord(expert_id=expert_id, domain=domain, layer=layer_idx, index=index)
        )
        self.registry.update_state(expert_id, "INITIALIZED")
        return ExpertCreationResult(True, expert_index=index, expert_id=expert_id)
