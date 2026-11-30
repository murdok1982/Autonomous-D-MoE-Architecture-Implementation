"""Digital-twin simulator for evolution strategies.

Every output is labelled ``SIMULATED`` or ``ESTIMATED``.  No simulated number is
ever reported as an inference result or a measured quality score.
"""

from __future__ import annotations

import copy
import math
import random
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EvidenceClass(str, Enum):
    SIMULATED = "SIMULATED"
    ESTIMATED = "ESTIMATED"
    MEASURED = "MEASURED"
    VERIFIED = "VERIFIED"


@dataclass
class TwinExpert:
    expert_id: str
    params: int
    memory_bytes: int
    activation_share: float
    generation: int = 0
    parent_ids: list[str] = field(default_factory=list)
    domain: str = "general"

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class TwinTopology:
    experts: list[TwinExpert]
    world_size: int = 1
    bytes_per_param: int = 2
    measured_baseline_loss: float | None = None
    measured_baseline_dataset: str | None = None

    def clone(self) -> TwinTopology:
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experts": [expert.to_dict() for expert in self.experts],
            "world_size": self.world_size,
            "bytes_per_param": self.bytes_per_param,
            "measured_baseline_loss": self.measured_baseline_loss,
            "measured_baseline_dataset": self.measured_baseline_dataset,
        }


class DigitalTwin:
    def __init__(self, topology: TwinTopology, seed: int = 42) -> None:
        self.topology = topology
        self.seed = seed
        self.rng = random.Random(seed)

    def _find(self, expert_id: str) -> TwinExpert:
        for expert in self.topology.experts:
            if expert.expert_id == expert_id:
                return expert
        raise KeyError(expert_id)

    def estimate_memory(self) -> int:
        return sum(expert.memory_bytes for expert in self.topology.experts)

    def estimate_routing_entropy(self) -> float:
        shares = [max(expert.activation_share, 1e-12) for expert in self.topology.experts]
        total = sum(shares)
        probs = [share / total for share in shares]
        return -sum(prob * math.log(prob) for prob in probs)

    def estimate_latency_ms(self, batch_size: int = 1, top_k: int = 2) -> float:
        # Explicit linear assumption: active experts + router + fixed overhead.
        base = 0.5
        per_expert = 0.15
        return round(base + per_expert * min(top_k, len(self.topology.experts)) * max(batch_size, 1), 6)

    def estimate_step(self, operations: list[dict[str, Any]]) -> dict[str, Any]:
        before = self.topology.to_dict()
        before_memory = self.estimate_memory()
        before_entropy = self.estimate_routing_entropy()
        applied: list[dict[str, Any]] = []
        for operation in operations:
            kind = operation.get("kind")
            if kind == "create":
                parent = self._find(operation["source"]) if operation.get("source") else None
                params = int(operation.get("params", parent.params if parent else 1_000_000))
                expert = TwinExpert(
                    expert_id=operation.get("expert_id", f"sim-{uuid.uuid4().hex[:8]}"),
                    params=params,
                    memory_bytes=params * self.topology.bytes_per_param,
                    activation_share=float(operation.get("activation_share", 0.05)),
                    generation=(parent.generation + 1) if parent else 0,
                    parent_ids=[parent.expert_id] if parent else [],
                    domain=operation.get("domain", "general"),
                )
                self.topology.experts.append(expert)
                applied.append({"kind": kind, "expert": expert.to_dict(), "evidence": EvidenceClass.SIMULATED.value})
            elif kind == "split":
                source = self._find(operation["source"])
                child = TwinExpert(
                    expert_id=operation.get("expert_id", f"sim-split-{uuid.uuid4().hex[:8]}"),
                    params=source.params,
                    memory_bytes=source.memory_bytes,
                    activation_share=source.activation_share / 2.0,
                    generation=source.generation + 1,
                    parent_ids=[source.expert_id],
                    domain=operation.get("domain", source.domain),
                )
                source.activation_share /= 2.0
                self.topology.experts.append(child)
                applied.append({"kind": kind, "source": source.expert_id, "expert": child.to_dict(), "evidence": EvidenceClass.SIMULATED.value})
            elif kind == "merge":
                target = self._find(operation["target"])
                source = self._find(operation["source"])
                target.activation_share += source.activation_share
                target.params = max(target.params, source.params)
                target.memory_bytes = max(target.memory_bytes, source.memory_bytes)
                self.topology.experts = [expert for expert in self.topology.experts if expert.expert_id != source.expert_id]
                applied.append({"kind": kind, "merged": [target.expert_id, source.expert_id], "evidence": EvidenceClass.SIMULATED.value})
            elif kind == "prune":
                target = self._find(operation["source"])
                if len(self.topology.experts) <= 1:
                    applied.append({"kind": kind, "source": target.expert_id, "applied": False, "reason": "would_remove_last_expert"})
                    continue
                self.topology.experts = [expert for expert in self.topology.experts if expert.expert_id != target.expert_id]
                applied.append({"kind": kind, "expert": target.expert_id, "evidence": EvidenceClass.SIMULATED.value})
            elif kind == "routing":
                temperature = float(operation.get("temperature", 1.0))
                if temperature <= 0:
                    raise ValueError("routing temperature must be positive")
                for expert in self.topology.experts:
                    expert.activation_share = expert.activation_share ** (1.0 / temperature)
                applied.append({"kind": kind, "temperature": temperature, "evidence": EvidenceClass.SIMULATED.value})
            else:
                raise ValueError(f"Unknown simulated operation {kind!r}")
        after_memory = self.estimate_memory()
        after_entropy = self.estimate_routing_entropy()
        return {
            "evidence_class": EvidenceClass.SIMULATED.value,
            "disclaimer": "No inference was executed. Memory/latency are analytic estimates; quality is not estimated.",
            "seed": self.seed,
            "before": {
                "experts": len(before["experts"]),
                "memory_bytes": before_memory,
                "routing_entropy": round(before_entropy, 6),
            },
            "after": {
                "experts": len(self.topology.experts),
                "memory_bytes": after_memory,
                "routing_entropy": round(after_entropy, 6),
            },
            "delta": {
                "experts": len(self.topology.experts) - len(before["experts"]),
                "memory_bytes": after_memory - before_memory,
                "memory_ratio": round(after_memory / (before_memory + 1e-9), 6),
                "routing_entropy": round(after_entropy - before_entropy, 6),
                "estimated_latency_ms": self.estimate_latency_ms(),
            },
            "operations": applied,
            "topology_after": self.topology.to_dict(),
            "measured_baseline_loss": self.topology.measured_baseline_loss,
            "measured_baseline_dataset": self.topology.measured_baseline_dataset,
        }

    def simulate_failure(self, scenario: str) -> dict[str, Any]:
        behaviours = {
            "candidate_oom": "Candidate is rejected; active version continues serving under leases.",
            "promotion_exception": "Promotion is not committed; the active pointer is unchanged.",
            "shadow_crash": "Shadow result is discarded; active version is unaffected.",
            "corrupt_artifact": "Manifest verification fails and the candidate never becomes ACTIVE.",
        }
        if scenario not in behaviours:
            raise ValueError(f"Unknown failure scenario {scenario!r}; known={sorted(behaviours)}")
        return {
            "evidence_class": EvidenceClass.SIMULATED.value,
            "scenario": scenario,
            "expected_behaviour": behaviours[scenario],
            "verified": False,
            "note": "This is a design scenario, not a fault-injection result.",
        }

    def replay(self, operations: list[dict[str, Any]]) -> dict[str, Any]:
        twin = DigitalTwin(copy.deepcopy(self.topology), seed=self.seed)
        return twin.estimate_step(operations)
