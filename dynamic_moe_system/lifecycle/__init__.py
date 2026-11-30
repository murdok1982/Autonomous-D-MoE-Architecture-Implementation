"""Expert lifecycle state machine with reversible retirement."""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.nn as nn

from dynamic_moe_system.adapters import MoEAdapter


class ExpertState(str, Enum):
    CREATED = "CREATED"
    INITIALIZED = "INITIALIZED"
    TRAINING = "TRAINING"
    EVALUATING = "EVALUATING"
    ACTIVE = "ACTIVE"
    FROZEN = "FROZEN"
    MERGING = "MERGING"
    PRUNING = "PRUNING"
    RETIRED = "RETIRED"
    RECOVERABLE = "RECOVERABLE"


VALID_TRANSITIONS: dict[ExpertState, set[ExpertState]] = {
    ExpertState.CREATED: {ExpertState.INITIALIZED, ExpertState.PRUNING},
    ExpertState.INITIALIZED: {ExpertState.TRAINING, ExpertState.EVALUATING, ExpertState.PRUNING},
    ExpertState.TRAINING: {ExpertState.EVALUATING, ExpertState.PRUNING},
    ExpertState.EVALUATING: {ExpertState.ACTIVE, ExpertState.TRAINING, ExpertState.PRUNING},
    ExpertState.ACTIVE: {ExpertState.FROZEN, ExpertState.MERGING, ExpertState.PRUNING},
    ExpertState.FROZEN: {ExpertState.ACTIVE, ExpertState.PRUNING},
    ExpertState.MERGING: {ExpertState.ACTIVE, ExpertState.PRUNING},
    ExpertState.PRUNING: {ExpertState.RETIRED},
    ExpertState.RETIRED: {ExpertState.RECOVERABLE},
    ExpertState.RECOVERABLE: {ExpertState.ACTIVE, ExpertState.PRUNING},
}


class InvalidTransitionError(ValueError):
    """Raised when the lifecycle state machine rejects a transition."""


class LifecycleError(RuntimeError):
    """Raised for checkpoint/recovery failures."""


@dataclass
class ExpertLifecycleRecord:
    expert_id: str
    layer: int
    index: int
    domain: str
    state: str = ExpertState.CREATED.value
    checkpoint: str | None = None
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    updated_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    history: list[dict[str, str]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExpertLifecycleManager:
    def __init__(self, state_path: str, checkpoint_dir: str, max_retired: int = 16) -> None:
        self.state_path = os.path.abspath(state_path)
        self.checkpoint_dir = os.path.abspath(checkpoint_dir)
        self.max_retired = max_retired
        self.records: dict[str, ExpertLifecycleRecord] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.state_path):
            return
        with open(self.state_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or not isinstance(payload.get("experts", []), list):
            raise LifecycleError("Lifecycle registry root must be an object with an experts list")
        for item in payload.get("experts", []):
            if not isinstance(item, dict):
                raise LifecycleError("Lifecycle entry must be an object")
            record = ExpertLifecycleRecord(**item)
            self.records[record.expert_id] = record

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.state_path), exist_ok=True)
        payload = {"schema_version": 1, "experts": [r.to_dict() for r in self.records.values()]}
        temporary = self.state_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(temporary, self.state_path)

    def register(self, expert_id: str, layer: int, index: int, domain: str) -> ExpertLifecycleRecord:
        if expert_id in self.records:
            raise LifecycleError(f"Expert {expert_id} already registered")
        record = ExpertLifecycleRecord(expert_id=expert_id, layer=layer, index=index, domain=domain)
        record.history.append({"state": record.state, "at": record.created_at})
        self.records[expert_id] = record
        self._save()
        return record

    def transition(self, expert_id: str, new_state: ExpertState | str) -> ExpertLifecycleRecord:
        record = self.records[expert_id]
        target = ExpertState(new_state)
        current = ExpertState(record.state)
        if target not in VALID_TRANSITIONS[current]:
            raise InvalidTransitionError(f"Illegal transition {current.value} -> {target.value}")
        if target is ExpertState.RETIRED:
            retired = [r for r in self.records.values() if r.state == ExpertState.RETIRED.value]
            if len(retired) >= self.max_retired:
                raise LifecycleError(f"Retired expert limit reached ({self.max_retired})")
        record.state = target.value
        record.updated_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        record.history.append({"state": target.value, "at": record.updated_at})
        self._save()
        return record

    # Checkpoint helpers ---------------------------------------------------
    def _expert_state(self, adapter: MoEAdapter, layer_idx: int, expert_idx: int) -> dict[str, torch.Tensor]:
        block = adapter.get_all_moe_blocks()[layer_idx][1]
        experts = block.experts
        state: dict[str, torch.Tensor] = {}
        if isinstance(experts, nn.ModuleList):
            for name, parameter in experts[expert_idx].named_parameters():
                state[name] = parameter.detach().cpu().clone()
        elif hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            state["gate_up_proj"] = experts.gate_up_proj.detach()[expert_idx].cpu().clone()
            state["down_proj"] = experts.down_proj.detach()[expert_idx].cpu().clone()
        else:
            raise LifecycleError("Unsupported expert container for checkpointing")
        return state

    def save_expert(self, expert_id: str, adapter: MoEAdapter) -> str:
        from safetensors.torch import save_file

        record = self.records[expert_id]
        state: dict[str, torch.Tensor] = {}
        for layer_idx in range(len(adapter.get_all_moe_blocks())):
            if record.index >= adapter.get_num_experts(layer_idx):
                raise LifecycleError(
                    f"Expert index {record.index} not present in layer {layer_idx}"
                )
            layer_state = self._expert_state(adapter, layer_idx, record.index)
            for name, tensor in layer_state.items():
                state[f"layer_{layer_idx}.{name}"] = tensor.contiguous()
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        path = os.path.join(self.checkpoint_dir, f"{expert_id.replace(':', '_')}.safetensors")
        save_file(state, path)
        manifest = {
            "expert_id": expert_id,
            "index": record.index,
            "layers": len(adapter.get_all_moe_blocks()),
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with open(path + ".json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        record.checkpoint = path
        self._save()
        return path

    def restore_expert(self, expert_id: str, adapter: MoEAdapter) -> None:
        from safetensors.torch import load_file

        record = self.records[expert_id]
        if not record.checkpoint or not os.path.exists(record.checkpoint):
            raise LifecycleError(f"No checkpoint available for expert {expert_id}")
        state = load_file(record.checkpoint, device="cpu")
        blocks = adapter.get_all_moe_blocks()
        for layer_idx in range(len(blocks)):
            if record.index >= adapter.get_num_experts(layer_idx):
                raise LifecycleError(
                    f"Expert index {record.index} is absent from layer {layer_idx}; cannot restore"
                )
            block = blocks[layer_idx][1]
            experts = block.experts
            if isinstance(experts, nn.ModuleList):
                target = experts[record.index]
                for name, parameter in target.named_parameters():
                    key = f"layer_{layer_idx}.{name}"
                    if key not in state:
                        raise LifecycleError(f"Checkpoint missing tensor {key}")
                    with torch.no_grad():
                        parameter.copy_(state[key].to(parameter.device, parameter.dtype))
            elif hasattr(experts, "gate_up_proj"):
                with torch.no_grad():
                    experts.gate_up_proj.data[record.index].copy_(
                        state[f"layer_{layer_idx}.gate_up_proj"].to(
                            experts.gate_up_proj.device, experts.gate_up_proj.dtype
                        )
                    )
                    experts.down_proj.data[record.index].copy_(
                        state[f"layer_{layer_idx}.down_proj"].to(
                            experts.down_proj.device, experts.down_proj.dtype
                        )
                    )
            else:
                raise LifecycleError("Unsupported expert container for restore")

    def retire(self, expert_id: str, adapter: MoEAdapter) -> str:
        record = self.records[expert_id]
        checkpoint = self.save_expert(expert_id, adapter)
        self.transition(expert_id, ExpertState.PRUNING)
        self.transition(expert_id, ExpertState.RETIRED)
        record.checkpoint = checkpoint
        self._save()
        return checkpoint

    def recover(self, expert_id: str, adapter: MoEAdapter) -> ExpertLifecycleRecord:
        record = self.records[expert_id]
        if ExpertState(record.state) is ExpertState.RETIRED:
            self.transition(expert_id, ExpertState.RECOVERABLE)
        self.restore_expert(expert_id, adapter)
        return self.transition(expert_id, ExpertState.ACTIVE)

    def list_by_state(self, state: ExpertState) -> list[ExpertLifecycleRecord]:
        return [r for r in self.records.values() if r.state == state.value]
