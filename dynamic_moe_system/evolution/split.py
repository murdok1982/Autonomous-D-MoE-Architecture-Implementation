"""Evidence-gated expert splitting with activation clustering and rollback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.core.events import EventBus, EventType
from dynamic_moe_system.evolution.access import copy_expert
from dynamic_moe_system.expert_genome.manager import ExpertGenomeManager
from dynamic_moe_system.hooks import capture_router_outputs


@dataclass
class SplitAnalysis:
    samples_considered: int
    samples_routed: int
    separation: float
    cluster_sizes: list[int]
    eligible: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class SplitResult:
    accepted: bool
    source_index: int
    new_index: int | None = None
    baseline_loss: float | None = None
    candidate_loss: float | None = None
    gain: float | None = None
    analysis: SplitAnalysis | None = None
    rolled_back: bool = False
    genome_id: str | None = None
    reason: str = ""
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.__dict__)
        payload["analysis"] = None if self.analysis is None else self.analysis.to_dict()
        return payload


def _kmeans_two(points: torch.Tensor, iterations: int = 20) -> tuple[torch.Tensor, torch.Tensor]:
    if points.size(0) < 2:
        raise ValueError("Need at least two points")
    first = points[0].clone()
    distances = (points - first).pow(2).sum(dim=-1)
    second = points[int(distances.argmax().item())].clone()
    centers = torch.stack([first, second])
    assignment = torch.zeros(points.size(0), dtype=torch.long)
    for _ in range(iterations):
        distances = torch.cdist(points, centers)
        new_assignment = distances.argmin(dim=-1)
        if torch.equal(new_assignment, assignment):
            break
        assignment = new_assignment
        for cluster in range(2):
            mask = assignment == cluster
            if bool(mask.any()):
                centers[cluster] = points[mask].mean(dim=0)
    return centers, assignment


class ExpertSplitter:
    def __init__(
        self,
        adapter: MoEAdapter,
        manager: ExpertGenomeManager | None = None,
        events: EventBus | None = None,
        min_separation: float = 0.5,
        min_routed_samples: int = 4,
    ) -> None:
        self.adapter = adapter
        self.manager = manager
        self.events = events
        self.min_separation = min_separation
        self.min_routed_samples = min_routed_samples

    # Evidence -------------------------------------------------------------
    def analyze(
        self,
        source_index: int,
        probe_loader: Any,
        layer_idx: int = 0,
        device: torch.device | None = None,
    ) -> SplitAnalysis:
        device = device or next(self.adapter.model.parameters()).device
        blocks = self.adapter.get_all_moe_blocks()
        block_name, _block = blocks[layer_idx]
        num_experts = self.adapter.get_num_experts(layer_idx)
        vectors: list[torch.Tensor] = []
        considered = 0
        self.adapter.model.eval()
        with capture_router_outputs(blocks) as captured:
            with torch.no_grad():
                for batch in probe_loader:
                    input_ids = batch["input_ids"].to(device)
                    attention_mask = batch.get("attention_mask")
                    if attention_mask is not None:
                        attention_mask = attention_mask.to(device)
                    self.adapter.model(input_ids=input_ids, attention_mask=attention_mask)
                    logits = captured.get(block_name)
                    if logits is None:
                        continue
                    if isinstance(logits, (tuple, list)):
                        logits = logits[0]
                    probs = F.softmax(logits.float(), dim=-1).reshape(-1, num_experts)
                    considered += probs.size(0)
                    top = probs.topk(k=min(2, num_experts), dim=-1).indices
                    mask = (top == source_index).any(dim=-1)
                    if bool(mask.any()):
                        vectors.append(probs[mask].cpu())
        if not vectors:
            return SplitAnalysis(considered, 0, 0.0, [], False, "no_samples_routed_to_source")
        points = torch.cat(vectors, dim=0)
        if points.size(0) < self.min_routed_samples:
            return SplitAnalysis(
                considered,
                points.size(0),
                0.0,
                [],
                False,
                f"insufficient_routed_samples ({points.size(0)} < {self.min_routed_samples})",
            )
        centers, assignment = _kmeans_two(points)
        within = sum(
            float((points[assignment == cluster] - centers[cluster]).pow(2).sum().item())
            for cluster in range(2)
            if bool((assignment == cluster).any())
        )
        total = float((points - points.mean(dim=0)).pow(2).sum().item()) + 1e-9
        separation = max(0.0, 1.0 - within / total)
        sizes = [int((assignment == cluster).sum().item()) for cluster in range(2)]
        eligible = (
            separation >= self.min_separation
            and all(size >= max(2, self.min_routed_samples // 2) for size in sizes)
        )
        return SplitAnalysis(
            considered,
            points.size(0),
            round(separation, 6),
            sizes,
            eligible,
            "eligible" if eligible else "insufficient_substructure",
        )

    # Operation ------------------------------------------------------------
    def split(
        self,
        source_index: int,
        domain: str,
        probe_loader: Any,
        evaluate: Callable[[], float],
        parent_ids: list[str] | None = None,
        min_gain: float = 0.0,
        retention_evaluator: Callable[[], float] | None = None,
        retention_tolerance: float = 0.02,
        train_candidate: Callable[[int], None] | None = None,
        layer_idx: int = 0,
        seed: int | None = None,
        force_analysis: bool = False,
    ) -> SplitResult:
        started = time.perf_counter()
        analysis = self.analyze(source_index, probe_loader, layer_idx=layer_idx)
        if not analysis.eligible and not force_analysis:
            return SplitResult(
                accepted=False,
                source_index=source_index,
                analysis=analysis,
                reason=f"rejected: {analysis.reason}",
                duration_seconds=time.perf_counter() - started,
            )
        baseline_loss = float(evaluate())
        baseline_retention = float(retention_evaluator()) if retention_evaluator else None
        snapshot = self.adapter._snapshot()
        try:
            new_index = self.adapter.add_expert_all_layers()
            copy_expert(self.adapter, source_index, new_index, noise_std=0.01, seed=seed)
            if train_candidate is not None:
                train_candidate(new_index)
        except Exception as exc:  # noqa: BLE001
            self.adapter._rollback(snapshot)
            return SplitResult(
                accepted=False,
                source_index=source_index,
                baseline_loss=baseline_loss,
                analysis=analysis,
                rolled_back=True,
                reason=f"split_failed: {exc}",
                duration_seconds=time.perf_counter() - started,
            )
        candidate_loss = float(evaluate())
        gain = baseline_loss - candidate_loss
        retention_ok = True
        if retention_evaluator is not None and baseline_retention is not None:
            retention = float(retention_evaluator())
            allowed = baseline_retention * (1.0 + retention_tolerance)
            retention_ok = retention <= allowed
        accepted = gain >= min_gain and retention_ok
        if not accepted:
            self.adapter._rollback(snapshot)
            reason = (
                f"insufficient_gain ({gain:.6f} < {min_gain})"
                if gain < min_gain
                else "retention_regression"
            )
            return SplitResult(
                accepted=False,
                source_index=source_index,
                baseline_loss=baseline_loss,
                candidate_loss=candidate_loss,
                gain=gain,
                analysis=analysis,
                rolled_back=True,
                reason=reason,
                duration_seconds=time.perf_counter() - started,
            )

        genome_id = None
        if self.manager is not None:
            genome = self.manager.register_creation(
                self.adapter,
                new_index,
                domain,
                parent_ids=parent_ids or [],
                specialization={"split_from": source_index, "separation": analysis.separation},
            )
            genome_id = genome.expert_id
            self.manager.record_evaluation(
                genome_id,
                dataset_id="split_probe",
                dataset_version="1",
                metrics={"loss": candidate_loss, "gain": gain},
                passed=True,
                split="validation",
            )
        if self.events is not None:
            self.events.publish(
                EventType.EXPERT_SPLIT,
                actor="splitter",
                payload={
                    "source_index": source_index,
                    "new_index": new_index,
                    "domain": domain,
                    "gain": gain,
                    "genome_id": genome_id,
                },
            )
        return SplitResult(
            accepted=True,
            source_index=source_index,
            new_index=new_index,
            baseline_loss=baseline_loss,
            candidate_loss=candidate_loss,
            gain=gain,
            analysis=analysis,
            genome_id=genome_id,
            reason="accepted",
            duration_seconds=time.perf_counter() - started,
        )
