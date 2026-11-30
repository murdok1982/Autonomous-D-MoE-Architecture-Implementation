"""Functional consolidation strategies with explicit validation and rollback."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.hooks import temporary_hooks


def _masked_router_hook(name: str, expert_index: int):
    def factory(module_name: str):
        def hook(module: nn.Module, inputs: Any, output: Any) -> torch.Tensor:
            logits = output.clone()
            logits[..., expert_index] = -1e9
            return logits

        return hook

    return factory


@dataclass
class FunctionalSignature:
    expert_id: str
    activation: list[float]
    behavior: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {"expert_id": self.expert_id, "activation": self.activation, "behavior": self.behavior}


def activation_signature(
    adapter: MoEAdapter,
    layer_idx: int,
    probe_loader: Any,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Mean routing probability per expert over a probe set (activation usage)."""
    device = device or next(adapter.model.parameters()).device
    blocks = adapter.get_all_moe_blocks()
    block_name, block = blocks[layer_idx]
    num_experts = adapter.get_num_experts(layer_idx)
    totals = torch.zeros(num_experts)
    count = 0
    adapter.model.eval()

    def callback(_name: str):
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> None:
            nonlocal count
            logits = output[0] if isinstance(output, (tuple, list)) else output
            probs = F.softmax(logits.float(), dim=-1).reshape(-1, num_experts).cpu()
            totals.add_(probs.sum(dim=0))
            count += probs.size(0)

        return hook

    with temporary_hooks([(block_name, block)], callback):
        with torch.no_grad():
            for batch in probe_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(device)
                adapter.model(input_ids=input_ids, attention_mask=attention_mask)
    return totals / max(count, 1)


def activation_similarity(adapter: MoEAdapter, layer_idx: int, idx_a: int, idx_b: int, probe_loader: Any) -> float:
    signature = activation_signature(adapter, layer_idx, probe_loader)
    a = signature[idx_a]
    b = signature[idx_b]
    return float(1.0 - (a - b).abs().item() / 2.0)


def functional_behavior(
    adapter: MoEAdapter,
    layer_idx: int,
    expert_index: int,
    probe_loader: Any,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Per-batch loss delta caused by masking one expert.

    This is a measured behavioural signature, not a weight-space proxy.
    """
    device = device or next(adapter.model.parameters()).device
    blocks = adapter.get_all_moe_blocks()
    block_name, block = blocks[layer_idx]
    adapter.model.eval()
    deltas: list[float] = []
    with torch.no_grad():
        for batch in probe_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            labels = batch["labels"].to(device)
            base_out = adapter.model(input_ids=input_ids, attention_mask=attention_mask)
            base_logits = base_out.logits if hasattr(base_out, "logits") else base_out[0]
            base_loss = _nll(base_logits, labels)
            with temporary_hooks([(block_name, block)], _masked_router_hook(block_name, expert_index)):
                masked_out = adapter.model(input_ids=input_ids, attention_mask=attention_mask)
                masked_logits = masked_out.logits if hasattr(masked_out, "logits") else masked_out[0]
                masked_loss = _nll(masked_logits, labels)
            deltas.append(float((masked_loss - base_loss).item()))
    return torch.tensor(deltas)


def _nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    if int((shift_labels != -100).sum().item()) == 0:
        return torch.zeros((), device=logits.device)
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    ) / int((shift_labels != -100).sum().item())


def functional_similarity(
    adapter: MoEAdapter,
    layer_idx: int,
    idx_a: int,
    idx_b: int,
    probe_loader: Any,
) -> float:
    a = functional_behavior(adapter, layer_idx, idx_a, probe_loader)
    b = functional_behavior(adapter, layer_idx, idx_b, probe_loader)
    if float(a.norm().item()) < 1e-12 or float(b.norm().item()) < 1e-12:
        return 1.0 if float((a - b).abs().max().item()) < 1e-12 else 0.0
    return float(F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item())


def fisher_weighted_merge(
    adapter: MoEAdapter,
    idx_a: int,
    idx_b: int,
    fisher_a: dict[str, torch.Tensor] | None = None,
    fisher_b: dict[str, torch.Tensor] | None = None,
    alpha: float = 0.5,
) -> dict[str, Any]:
    """Merge all layers of expert B into A with Fisher weights when available."""
    if idx_a < 2 or idx_b < 2:
        raise ValueError("Foundational experts cannot be merged")
    if idx_a == idx_b:
        raise ValueError("Cannot merge an expert with itself")
    merged_tensors = 0
    for layer_idx in range(len(adapter.get_all_moe_blocks())):
        block = adapter.get_all_moe_blocks()[layer_idx][1]
        experts = block.experts
        if isinstance(experts, nn.ModuleList):
            pairs = zip(
                experts[idx_a].named_parameters(),
                experts[idx_b].named_parameters(),
                strict=False,
            )
            for (name_a, pa), (_name_b, pb) in pairs:
                fa = _fisher_value(fisher_a, layer_idx, name_a)
                fb = _fisher_value(fisher_b, layer_idx, name_a)
                weight_a = _normalised_weight(fa, fb, alpha)
                with torch.no_grad():
                    pa.data.copy_(weight_a * pa.data + (1.0 - weight_a) * pb.data)
                merged_tensors += 1
        elif hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            for tensor_name in ("gate_up_proj", "down_proj"):
                tensor = getattr(experts, tensor_name)
                fa = _fisher_value(fisher_a, layer_idx, tensor_name)
                fb = _fisher_value(fisher_b, layer_idx, tensor_name)
                weight_a = _normalised_weight(fa, fb, alpha)
                with torch.no_grad():
                    tensor.data[idx_a].copy_(
                        weight_a * tensor.data[idx_a] + (1.0 - weight_a) * tensor.data[idx_b]
                    )
                merged_tensors += 1
        else:
            raise TypeError("Unsupported expert container")
    return {"merged_tensors": merged_tensors, "alpha": alpha, "strategy": "fisher_weighted"}


def _fisher_value(fisher: dict[str, torch.Tensor] | None, layer_idx: int, name: str) -> float:
    if not fisher:
        return 0.0
    for key in (name, f"layer_{layer_idx}.{name}", f"{layer_idx}.{name}"):
        if key in fisher:
            return float(fisher[key].detach().float().mean().item())
    return 0.0


def _normalised_weight(fa: float, fb: float, alpha: float) -> float:
    if not math.isfinite(fa) or not math.isfinite(fb) or fa + fb <= 0:
        return alpha
    return fa / (fa + fb)


@dataclass
class FunctionalConsolidationResult:
    merged: bool
    strategy: str
    layer_idx: int
    idx_a: int
    idx_b: int
    similarity: float | None = None
    before_metric: float | None = None
    after_metric: float | None = None
    rolled_back: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class FunctionalConsolidation:
    def __init__(self, adapter: MoEAdapter) -> None:
        self.adapter = adapter

    def consolidate(
        self,
        layer_idx: int,
        idx_a: int,
        idx_b: int,
        evaluator: Callable[[], float],
        probe_loader: Any,
        strategy: str = "functional",
        min_similarity: float = 0.8,
        tolerance: float = 0.02,
        fisher_a: dict[str, torch.Tensor] | None = None,
        fisher_b: dict[str, torch.Tensor] | None = None,
    ) -> FunctionalConsolidationResult:
        if strategy not in {"activation", "functional", "fisher"}:
            raise ValueError(f"Unknown consolidation strategy {strategy!r}")
        similarity: float | None = None
        if strategy == "activation":
            similarity = activation_similarity(self.adapter, layer_idx, idx_a, idx_b, probe_loader)
        elif strategy == "functional":
            similarity = functional_similarity(self.adapter, layer_idx, idx_a, idx_b, probe_loader)
        if similarity is not None and similarity < min_similarity:
            return FunctionalConsolidationResult(
                False,
                strategy,
                layer_idx,
                idx_a,
                idx_b,
                similarity=similarity,
                reason=f"functional_similarity_below_threshold ({similarity:.4f} < {min_similarity})",
            )
        snapshot = self.adapter._snapshot()
        before = float(evaluator())
        try:
            if strategy == "fisher":
                fisher_weighted_merge(self.adapter, idx_a, idx_b, fisher_a, fisher_b)
                # Consolidation means the merged expert replaces the pair.
                self.adapter.remove_expert_all_layers(idx_b)
            else:
                from dynamic_moe_system.moe_consolidator import MoEConsolidator

                consolidator = MoEConsolidator(self.adapter.model)
                for target_layer in range(len(self.adapter.get_all_moe_blocks())):
                    consolidator.merge_two_experts(target_layer, idx_a, idx_b, alpha=0.5)
        except Exception as exc:  # noqa: BLE001
            self.adapter._rollback(snapshot)
            return FunctionalConsolidationResult(
                False, strategy, layer_idx, idx_a, idx_b, similarity, before, rolled_back=True, reason=f"merge_failed: {exc}"
            )
        after = float(evaluator())
        allowed = before * (1.0 + tolerance)
        if after > allowed:
            self.adapter._rollback(snapshot)
            return FunctionalConsolidationResult(
                False,
                strategy,
                layer_idx,
                idx_a,
                idx_b,
                similarity,
                before,
                after,
                rolled_back=True,
                reason=f"quality_regression ({after:.6f} > {allowed:.6f})",
            )
        return FunctionalConsolidationResult(
            True, strategy, layer_idx, idx_a, idx_b, similarity, before, after, reason="validated"
        )
