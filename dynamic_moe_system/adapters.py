"""MoE adapters with atomic surgery, exact integrity checks and persistence.

The adapter layer is the only place allowed to mutate the expert topology of a
model.  All multi-layer operations are transactional: a failure in any layer
restores both structure and tensor state.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.persistence.integrity import (
    IntegritySnapshot,
    IntegrityVerification,
    ParameterIntegrityVerifier,
)


class SurgeryError(RuntimeError):
    """Raised when a structural operation cannot be completed atomically."""


class DynamicRouterGate(nn.Module):
    """Router with physically isolated frozen rows and trainable dynamic rows.

    ``state_dict`` intentionally exposes a normal ``weight``/``bias`` pair so
    that checkpoints remain compatible with ``nn.Linear`` based Hugging Face
    models.  ``_load_from_state_dict`` splits those tensors back into the two
    internal parameter groups, which makes round-trips lossless.
    """

    def __init__(
        self,
        old_weight: torch.Tensor,
        new_row: torch.Tensor,
        old_bias: torch.Tensor | None = None,
        new_bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.old_weight = nn.Parameter(old_weight.detach().clone(), requires_grad=False)
        self.new_weight = nn.Parameter(new_row.detach().clone(), requires_grad=True)
        self.in_features = int(old_weight.shape[1])
        self.old_rows = int(old_weight.shape[0])
        self.out_features = self.old_rows + int(new_row.shape[0])

        if old_bias is not None:
            self.old_bias = nn.Parameter(old_bias.detach().clone(), requires_grad=False)
            nb = new_bias if new_bias is not None else torch.zeros(
                new_row.shape[0], device=old_bias.device, dtype=old_bias.dtype
            )
            self.new_bias = nn.Parameter(nb.detach().clone(), requires_grad=True)
        else:
            self.register_parameter("old_bias", None)
            self.register_parameter("new_bias", None)

    @property
    def weight(self) -> torch.Tensor:
        return torch.cat([self.old_weight, self.new_weight], dim=0)

    @property
    def bias(self) -> torch.Tensor | None:
        if self.old_bias is None or self.new_bias is None:
            return None
        return torch.cat([self.old_bias, self.new_bias], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def _save_to_state_dict(self, destination: dict[str, Any], prefix: str, keep_vars: bool) -> None:
        w = self.weight if keep_vars else self.weight.detach()
        destination[prefix + "weight"] = w
        b = self.bias
        if b is not None:
            destination[prefix + "bias"] = b if keep_vars else b.detach()

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        weight = state_dict.get(prefix + "weight")
        if weight is None:
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )
            return
        if weight.shape[0] != self.out_features:
            error_msgs.append(
                f"DynamicRouterGate {prefix} expected {self.out_features} router rows, got {weight.shape[0]}"
            )
            return
        with torch.no_grad():
            self.old_weight.copy_(weight[: self.old_rows].to(self.old_weight))
            self.new_weight.copy_(weight[self.old_rows :].to(self.new_weight))
        bias = state_dict.get(prefix + "bias")
        if bias is not None and self.bias is not None:
            if bias.shape[0] != self.out_features:
                error_msgs.append(
                    f"DynamicRouterGate {prefix} expected {self.out_features} bias rows, got {bias.shape[0]}"
                )
                return
            with torch.no_grad():
                assert self.old_bias is not None and self.new_bias is not None
                self.old_bias.copy_(bias[: self.old_rows].to(self.old_bias))
                self.new_bias.copy_(bias[self.old_rows :].to(self.new_bias))
        elif bias is not None and self.bias is None:
            error_msgs.append(f"DynamicRouterGate {prefix} received unexpected bias")

    def to_standard_linear(self) -> nn.Linear:
        has_bias = self.bias is not None
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.old_weight.device,
            dtype=self.old_weight.dtype,
        )
        with torch.no_grad():
            linear.weight.copy_(self.weight)
            if has_bias and linear.bias is not None and self.bias is not None:
                linear.bias.copy_(self.bias)
        return linear

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, old_rows={self.old_rows}"


@dataclass
class SurgeryRecord:
    operation: str
    layer_name: str
    expert_index: int
    success: bool
    rolled_back: bool = False
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class MoEAdapter(ABC):
    """Abstract interaction layer for modular and fused MoE architectures."""

    architecture = "generic"
    supports_dynamic_experts = False

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self._protected_experts: int | None = None
        self._grad_hooks: list[Any] = []
        self.surgery_log: list[SurgeryRecord] = []

    # ------------------------------------------------------------------ topology
    @abstractmethod
    def get_all_moe_blocks(self) -> list[tuple[str, nn.Module]]:
        """Return ``(qualified_name, block)`` for every MoE block."""

    @abstractmethod
    def get_num_experts(self, layer_idx: int) -> int:
        """Return the current number of experts in a layer."""

    @abstractmethod
    def get_router(self, layer_idx: int) -> nn.Module:
        """Return the router/gate module of a layer."""

    @abstractmethod
    def get_experts(self, layer_idx: int) -> Any:
        """Return the expert container of a layer."""

    @abstractmethod
    def add_expert(self, layer_idx: int) -> int:
        """Add one expert to a layer and return its index."""

    @abstractmethod
    def remove_expert(self, layer_idx: int, expert_idx: int) -> bool:
        """Remove one expert from a layer."""

    @abstractmethod
    def freeze_base_experts(self, num_base_experts: int = 2) -> dict[str, Any]:
        """Freeze all base knowledge and enable gradients for the newest expert."""

    # ------------------------------------------------------------- transactions
    def _snapshot(self) -> dict[str, Any]:
        config = self.get_model_config()
        config_state: dict[str, Any] = {}
        if config is not None:
            for attr in ("num_experts", "num_local_experts"):
                if hasattr(config, attr):
                    config_state[attr] = getattr(config, attr)
        return {
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "counts": [self.get_num_experts(i) for i in range(len(self.get_all_moe_blocks()))],
            "config": config_state,
        }

    def _restore_gate_from_snapshot(self, name: str, block: nn.Module, snapshot: dict[str, Any]) -> None:
        state = snapshot["state_dict"]
        weight_key = f"{name}.gate.weight" if name else "gate.weight"
        if weight_key not in state:
            return
        weight = state[weight_key]
        bias = state.get(f"{name}.gate.bias" if name else "gate.bias")
        gate = nn.Linear(
            weight.shape[1],
            weight.shape[0],
            bias=bias is not None,
            device=weight.device,
            dtype=weight.dtype,
        )
        with torch.no_grad():
            gate.weight.copy_(weight)
            if bias is not None and gate.bias is not None:
                gate.bias.copy_(bias)
        block.gate = gate

    def _rollback(self, snapshot: dict[str, Any], current_counts: list[int] | None = None) -> None:
        blocks = self.get_all_moe_blocks()
        target_counts = snapshot["counts"]
        for layer_idx, (name, block) in enumerate(blocks):
            target = target_counts[layer_idx]
            while self.get_num_experts(layer_idx) > target:
                self._remove_last_expert_raw(layer_idx)
            while self.get_num_experts(layer_idx) < target:
                self.add_expert(layer_idx)
            self._restore_gate_from_snapshot(name, block, snapshot)
        try:
            self.model.load_state_dict(snapshot["state_dict"], strict=False)
        finally:
            config = self.get_model_config()
            if config is not None:
                for attr, value in snapshot["config"].items():
                    setattr(config, attr, value)
            self._protected_experts = None
            self._clear_grad_hooks()

    def _remove_last_expert_raw(self, layer_idx: int) -> None:
        blocks = self.get_all_moe_blocks()
        _, block = blocks[layer_idx]
        if hasattr(block, "experts") and isinstance(block.experts, nn.ModuleList):
            if len(block.experts) > 0:
                del block.experts[-1]
        elif hasattr(block, "experts") and hasattr(block.experts, "gate_up_proj"):
            experts = block.experts
            with torch.no_grad():
                experts.gate_up_proj = nn.Parameter(experts.gate_up_proj.data[:-1].clone())
                experts.down_proj = nn.Parameter(experts.down_proj.data[:-1].clone())
            if hasattr(experts, "num_experts"):
                experts.num_experts = int(experts.gate_up_proj.shape[0])

    def add_expert_all_layers(self) -> int:
        """Atomically add one expert to every MoE layer."""
        blocks = self.get_all_moe_blocks()
        if not blocks:
            raise SurgeryError("No MoE blocks found in the model.")
        initial_counts = [self.get_num_experts(i) for i in range(len(blocks))]
        if len(set(initial_counts)) != 1:
            raise SurgeryError(f"Inconsistent expert counts before surgery: {initial_counts}")
        snapshot = self._snapshot()
        created: list[int] = []
        try:
            for layer_idx in range(len(blocks)):
                created.append(self.add_expert(layer_idx))
            if len(set(created)) != 1:
                raise SurgeryError(f"Inconsistent new expert indices: {created}")
            final_counts = [self.get_num_experts(i) for i in range(len(blocks))]
            if final_counts != [count + 1 for count in initial_counts]:
                raise SurgeryError(f"Postcondition failed: {initial_counts} -> {final_counts}")
        except Exception as exc:
            self._rollback(snapshot)
            for name, _ in blocks:
                self.surgery_log.append(
                    SurgeryRecord("add_all_layers", name, -1, success=False, rolled_back=True, error=str(exc))
                )
            raise SurgeryError(f"Atomic expansion failed and was rolled back: {exc}") from exc

        for name, _ in blocks:
            self.surgery_log.append(
                SurgeryRecord("add_all_layers", name, created[0], success=True)
            )
        return created[0]

    def remove_expert_all_layers(self, expert_idx: int) -> bool:
        """Atomically remove one expert from every layer.

        Returns ``True`` only when every layer removed the expert and the
        postcondition was verified.  Returns ``False`` after a complete
        rollback; it never reports partial success.
        """
        blocks = self.get_all_moe_blocks()
        if not blocks:
            return False
        initial_counts = [self.get_num_experts(i) for i in range(len(blocks))]
        for layer_idx in range(len(blocks)):
            if expert_idx >= initial_counts[layer_idx]:
                raise IndexError(f"Expert {expert_idx} does not exist in layer {layer_idx}")
        snapshot = self._snapshot()
        try:
            for layer_idx in range(len(blocks)):
                removed = self.remove_expert(layer_idx, expert_idx)
                if not removed:
                    raise SurgeryError(f"Layer {layer_idx} refused to remove expert {expert_idx}")
            final_counts = [self.get_num_experts(i) for i in range(len(blocks))]
            expected = [count - 1 for count in initial_counts]
            if final_counts != expected:
                raise SurgeryError(f"Postcondition failed: {initial_counts} -> {final_counts}, expected {expected}")
        except Exception as exc:
            self._rollback(snapshot)
            for name, _ in blocks:
                self.surgery_log.append(
                    SurgeryRecord("remove_all_layers", name, expert_idx, success=False, rolled_back=True, error=str(exc))
                )
            return False
        for name, _ in blocks:
            self.surgery_log.append(
                SurgeryRecord("remove_all_layers", name, expert_idx, success=True)
            )
        return True

    # --------------------------------------------------------------- integrity
    def _block_for_parameter(self, name: str, block_names: list[str]) -> str | None:
        matches = [b for b in block_names if name == b or name.startswith(b + ".")]
        return max(matches, key=len) if matches else None

    def _protected_count(self, layer_idx: int) -> int:
        num = self.get_num_experts(layer_idx)
        if self._protected_experts is None:
            return num
        return min(self._protected_experts, num)

    def iter_base_parameter_tensors(self) -> Iterable[tuple[str, torch.Tensor]]:
        """Yield the exact tensors that constitute protected base knowledge.

        Non-MoE parameters are always included.  For MoE parameters only the
        rows/slices that predate the newest expert are included, so newly
        trained experts do not invalidate the base fingerprint.
        """
        blocks = self.get_all_moe_blocks()
        block_names = [name for name, _ in blocks]
        block_params_prefixes: list[str] = []

        parameter_map = dict(self.model.named_parameters())
        for name, tensor in parameter_map.items():
            owner = self._block_for_parameter(name, block_names)
            if owner is None:
                yield name, tensor
                continue
            relative = name[len(owner) + 1 :] if name != owner else name
            if relative.startswith("experts") or relative.startswith("gate"):
                block_params_prefixes.append(name)
                continue
            yield name, tensor

        for layer_idx, (bname, block) in enumerate(blocks):
            protected = self._protected_count(layer_idx)
            experts = getattr(block, "experts", None)
            if isinstance(experts, nn.ModuleList):
                for idx in range(protected):
                    for pname, tensor in experts[idx].named_parameters():
                        yield f"{bname}.experts.{idx}.{pname}", tensor
                gate = getattr(block, "gate", None)
                if gate is not None and hasattr(gate, "weight"):
                    yield f"{bname}.gate.weight.base", gate.weight[:protected]
                    if getattr(gate, "bias", None) is not None:
                        yield f"{bname}.gate.bias.base", gate.bias[:protected]
            elif experts is not None and hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
                yield f"{bname}.experts.gate_up_proj.base", experts.gate_up_proj[:protected]
                yield f"{bname}.experts.down_proj.base", experts.down_proj[:protected]
                gate = getattr(block, "gate", None)
                if gate is not None and hasattr(gate, "weight"):
                    yield f"{bname}.gate.weight.base", gate.weight[:protected]
                    if getattr(gate, "bias", None) is not None:
                        yield f"{bname}.gate.bias.base", gate.bias[:protected]

    def capture_base_integrity(self) -> IntegritySnapshot:
        return ParameterIntegrityVerifier.capture(_BaseTensorView(self.iter_base_parameter_tensors()))

    def verify_base_integrity(self, snapshot: IntegritySnapshot) -> IntegrityVerification:
        return ParameterIntegrityVerifier.verify(_BaseTensorView(self.iter_base_parameter_tensors()), snapshot)

    def compute_base_parameter_hash(self) -> str:
        """Exact SHA-256 over protected base parameters.

        Includes parameter names, shapes, dtypes and original bytes.  It does
        not cast tensors to float32 and does not depend solely on
        ``requires_grad``.
        """
        return self.capture_base_integrity().model_digest

    # --------------------------------------------------------------- freezing
    def _clear_grad_hooks(self) -> None:
        for handle in self._grad_hooks:
            try:
                handle.remove()
            except Exception:
                pass
        self._grad_hooks.clear()

    # -------------------------------------------------------------- persistence
    def get_model_config(self) -> Any:
        return getattr(self.model, "config", None)

    def _router_metadata(self) -> dict[str, Any]:
        blocks = self.get_all_moe_blocks()
        entries: dict[str, Any] = {}
        for layer_idx, (name, block) in enumerate(blocks):
            gate = getattr(block, "gate", None)
            entry: dict[str, Any] = {
                "num_experts": self.get_num_experts(layer_idx),
                "router_class": type(gate).__name__ if gate is not None else None,
            }
            if isinstance(gate, DynamicRouterGate):
                entry["old_rows"] = gate.old_rows
                entry["has_bias"] = gate.bias is not None
            entries[name] = entry
        return {
            "architecture": self.architecture,
            "adapter": type(self).__name__,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base_parameter_hash": self.compute_base_parameter_hash(),
            "moe_blocks": entries,
        }

    def save_model(self, path: str) -> dict[str, Any]:
        os.makedirs(path, exist_ok=True)
        metadata = self._router_metadata()
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(path, safe_serialization=True)
            config = self.get_model_config()
            if config is not None and hasattr(config, "save_pretrained"):
                config.save_pretrained(path)
        else:
            from safetensors.torch import save_file

            save_file({k: v.contiguous() for k, v in self.model.state_dict().items()}, os.path.join(path, "model.safetensors"))
        with open(os.path.join(path, "moe_adapter.json"), "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)
        return metadata


class _BaseTensorView(nn.Module):
    """Tiny module wrapper so the integrity verifier can consume arbitrary tensors."""

    def __init__(self, tensors: Iterable[tuple[str, torch.Tensor]]) -> None:
        super().__init__()
        self._tensors = list(tensors)

    def named_parameters(self, prefix: str = "", recurse: bool = True):  # type: ignore[override]
        for name, tensor in self._tensors:
            yield name, tensor


class ModularMoEAdapter(MoEAdapter):
    """Adapter for MoE blocks whose ``experts`` attribute is a ``ModuleList``."""

    architecture = "modular_modulelist"
    supports_dynamic_experts = True

    def get_all_moe_blocks(self) -> list[tuple[str, nn.Module]]:
        blocks = []
        for name, module in self.model.named_modules():
            has_experts = hasattr(module, "experts") and isinstance(module.experts, nn.ModuleList)
            has_gate = hasattr(module, "gate") and hasattr(module.gate, "weight")
            if has_experts and has_gate:
                blocks.append((name, module))
        return blocks

    def get_num_experts(self, layer_idx: int) -> int:
        return len(self.get_all_moe_blocks()[layer_idx][1].experts)

    def get_router(self, layer_idx: int) -> nn.Module:
        return self.get_all_moe_blocks()[layer_idx][1].gate

    def get_experts(self, layer_idx: int) -> nn.ModuleList:
        return self.get_all_moe_blocks()[layer_idx][1].experts

    def add_expert(self, layer_idx: int) -> int:
        _, block = self.get_all_moe_blocks()[layer_idx]
        experts: nn.ModuleList = block.experts
        gate = block.gate
        current_num = len(experts)

        new_expert = copy.deepcopy(experts[0])
        for param in new_expert.parameters():
            if param.dim() > 1:
                nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                param.data.mul_(0.1)
            elif param.dim() == 1:
                nn.init.zeros_(param)

        reference = next(experts[0].parameters())
        new_expert.to(device=reference.device, dtype=reference.dtype)

        old_w = gate.weight.detach().clone()
        hidden_dim = old_w.shape[1]
        new_row = torch.randn(1, hidden_dim, device=old_w.device, dtype=old_w.dtype)
        new_row = (new_row / (new_row.norm(p=2, keepdim=True) + 1e-8)) * 0.005
        has_bias = getattr(gate, "bias", None) is not None
        old_b = gate.bias.detach().clone() if has_bias and gate.bias is not None else None
        new_bias = torch.zeros(1, device=old_w.device, dtype=old_w.dtype) if has_bias else None
        new_gate = DynamicRouterGate(old_weight=old_w, new_row=new_row, old_bias=old_b, new_bias=new_bias)

        experts.append(new_expert)
        block.gate = new_gate
        self._sync_config(current_num + 1)
        return current_num

    def remove_expert(self, layer_idx: int, expert_idx: int) -> bool:
        if expert_idx < 2:
            raise ValueError(f"Expert {expert_idx} is foundational and cannot be removed.")
        _, block = self.get_all_moe_blocks()[layer_idx]
        experts: nn.ModuleList = block.experts
        gate = block.gate
        current_num = len(experts)
        if expert_idx >= current_num:
            return False

        old_w = gate.weight.detach().clone()
        has_bias = getattr(gate, "bias", None) is not None
        new_w = torch.cat([old_w[:expert_idx], old_w[expert_idx + 1 :]], dim=0)
        new_bias = None
        if has_bias and gate.bias is not None:
            old_b = gate.bias.detach().clone()
            new_bias = torch.cat([old_b[:expert_idx], old_b[expert_idx + 1 :]], dim=0)

        linear = nn.Linear(old_w.shape[1], current_num - 1, bias=has_bias, device=old_w.device, dtype=old_w.dtype)
        with torch.no_grad():
            linear.weight.copy_(new_w)
            if has_bias and new_bias is not None and linear.bias is not None:
                linear.bias.copy_(new_bias)

        del experts[expert_idx]
        block.gate = linear
        self._sync_config(current_num - 1)
        return True

    def _sync_config(self, num_experts: int) -> None:
        cfg = self.get_model_config()
        if cfg is None:
            return
        for attr in ("num_experts", "num_local_experts"):
            if hasattr(cfg, attr):
                setattr(cfg, attr, num_experts)

    def freeze_base_experts(self, num_base_experts: int = 2) -> dict[str, Any]:
        for param in self.model.parameters():
            param.requires_grad = False
        self._clear_grad_hooks()

        blocks = self.get_all_moe_blocks()
        for _layer_idx, (_, block) in enumerate(blocks):
            last_expert = block.experts[-1]
            for param in last_expert.parameters():
                param.requires_grad = True

            gate = block.gate
            if isinstance(gate, DynamicRouterGate):
                gate.old_weight.requires_grad = False
                gate.new_weight.requires_grad = True
                if gate.new_bias is not None:
                    gate.new_bias.requires_grad = True
            elif hasattr(gate, "weight"):
                target_idx = gate.weight.shape[0] - 1
                gate.weight.requires_grad = True
                self._grad_hooks.append(gate.weight.register_hook(_row_mask_hook(target_idx)))
                if getattr(gate, "bias", None) is not None:
                    gate.bias.requires_grad = True
                    self._grad_hooks.append(gate.bias.register_hook(_row_mask_hook(target_idx)))

        self._protected_experts = max(0, min(len(blocks[0][1].experts) - 1, self.get_num_experts(0) - 1))
        return self._freeze_stats()

    def _freeze_stats(self) -> dict[str, Any]:
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "trainable_pct": (trainable / total * 100.0) if total else 0.0,
            "protected_experts": self._protected_experts,
        }


def _row_mask_hook(target_idx: int) -> Callable[[torch.Tensor], torch.Tensor]:
    def hook(grad: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(grad)
        mask[target_idx] = 1.0
        return grad * mask

    return hook


class FusedTensorMoEAdapter(MoEAdapter):
    """Adapter for packed 3D expert tensors (Qwen2-MoE, Mixtral)."""

    architecture = "fused_3d_tensors"
    supports_dynamic_experts = True

    def get_all_moe_blocks(self) -> list[tuple[str, nn.Module]]:
        blocks = []
        for name, module in self.model.named_modules():
            experts = getattr(module, "experts", None)
            is_fused = experts is not None and hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj")
            has_gate = hasattr(module, "gate") and hasattr(module.gate, "weight")
            if is_fused and has_gate:
                blocks.append((name, module))
        return blocks

    def get_num_experts(self, layer_idx: int) -> int:
        return int(self.get_all_moe_blocks()[layer_idx][1].gate.weight.shape[0])

    def get_router(self, layer_idx: int) -> nn.Module:
        return self.get_all_moe_blocks()[layer_idx][1].gate

    def get_experts(self, layer_idx: int) -> Any:
        return self.get_all_moe_blocks()[layer_idx][1].experts

    def add_expert(self, layer_idx: int) -> int:
        _, block = self.get_all_moe_blocks()[layer_idx]
        experts = block.experts
        gate = block.gate
        current_num = int(gate.weight.shape[0])
        device = gate.weight.device
        dtype = gate.weight.dtype

        old_gup = experts.gate_up_proj.data
        new_gup_slice = torch.empty(1, old_gup.shape[1], old_gup.shape[2], device=device, dtype=dtype)
        nn.init.kaiming_uniform_(new_gup_slice, a=math.sqrt(5))
        new_gup_slice.mul_(0.1)
        expanded_gup = torch.cat([old_gup, new_gup_slice], dim=0)

        old_down = experts.down_proj.data
        new_down_slice = torch.empty(1, old_down.shape[1], old_down.shape[2], device=device, dtype=dtype)
        nn.init.kaiming_uniform_(new_down_slice, a=math.sqrt(5))
        new_down_slice.mul_(0.1)
        expanded_down = torch.cat([old_down, new_down_slice], dim=0)

        old_gw = gate.weight.data
        new_row = torch.randn(1, old_gw.shape[1], device=device, dtype=dtype)
        new_row = (new_row / (new_row.norm(p=2, keepdim=True) + 1e-8)) * 0.005
        expanded_gw = torch.cat([old_gw, new_row], dim=0)

        has_bias = getattr(gate, "bias", None) is not None
        expanded_b = None
        if has_bias and gate.bias is not None:
            expanded_b = torch.cat([gate.bias.data, torch.zeros(1, device=device, dtype=dtype)], dim=0)

        # Commit all structural changes together.
        experts.gate_up_proj = nn.Parameter(expanded_gup)
        experts.down_proj = nn.Parameter(expanded_down)
        gate.weight = nn.Parameter(expanded_gw)
        if expanded_b is not None:
            gate.bias = nn.Parameter(expanded_b)

        for owner in (experts, gate):
            if hasattr(owner, "num_experts"):
                owner.num_experts = current_num + 1
        self._sync_config(current_num + 1)
        return current_num

    def _sync_config(self, num_experts: int) -> None:
        cfg = self.get_model_config()
        if cfg is None:
            return
        for attr in ("num_experts", "num_local_experts"):
            if hasattr(cfg, attr):
                setattr(cfg, attr, num_experts)

    def remove_expert(self, layer_idx: int, expert_idx: int) -> bool:
        if expert_idx < 2:
            raise ValueError(f"Expert {expert_idx} is foundational and cannot be removed.")
        _, block = self.get_all_moe_blocks()[layer_idx]
        experts = block.experts
        gate = block.gate
        current_num = int(gate.weight.shape[0])
        if expert_idx >= current_num:
            return False

        new_gup = torch.cat([experts.gate_up_proj.data[:expert_idx], experts.gate_up_proj.data[expert_idx + 1 :]], dim=0)
        new_down = torch.cat([experts.down_proj.data[:expert_idx], experts.down_proj.data[expert_idx + 1 :]], dim=0)
        new_gw = torch.cat([gate.weight.data[:expert_idx], gate.weight.data[expert_idx + 1 :]], dim=0)
        new_b = None
        if getattr(gate, "bias", None) is not None and gate.bias is not None:
            new_b = torch.cat([gate.bias.data[:expert_idx], gate.bias.data[expert_idx + 1 :]], dim=0)

        experts.gate_up_proj = nn.Parameter(new_gup)
        experts.down_proj = nn.Parameter(new_down)
        gate.weight = nn.Parameter(new_gw)
        if new_b is not None:
            gate.bias = nn.Parameter(new_b)

        for owner in (experts, gate):
            if hasattr(owner, "num_experts"):
                owner.num_experts = current_num - 1
        self._sync_config(current_num - 1)
        return True

    def freeze_base_experts(self, num_base_experts: int = 2) -> dict[str, Any]:
        for param in self.model.parameters():
            param.requires_grad = False
        self._clear_grad_hooks()

        blocks = self.get_all_moe_blocks()
        for _, block in blocks:
            experts = block.experts
            gate = block.gate
            last_idx = int(gate.weight.shape[0]) - 1

            experts.gate_up_proj.requires_grad = True
            experts.down_proj.requires_grad = True
            # Shared tensors cannot be frozen slice-wise.  Mark them so the
            # trainer disables weight decay; rows are protected by hooks.
            experts.gate_up_proj._dmo_partial_trainable = True  # type: ignore[attr-defined]
            experts.down_proj._dmo_partial_trainable = True  # type: ignore[attr-defined]

            self._grad_hooks.append(experts.gate_up_proj.register_hook(_row_mask_hook(last_idx)))
            self._grad_hooks.append(experts.down_proj.register_hook(_row_mask_hook(last_idx)))

            gate.weight.requires_grad = True
            gate.weight._dmo_partial_trainable = True  # type: ignore[attr-defined]
            self._grad_hooks.append(gate.weight.register_hook(_row_mask_hook(last_idx)))
            if getattr(gate, "bias", None) is not None and gate.bias is not None:
                gate.bias.requires_grad = True
                gate.bias._dmo_partial_trainable = True  # type: ignore[attr-defined]
                self._grad_hooks.append(gate.bias.register_hook(_row_mask_hook(last_idx)))

        self._protected_experts = max(0, self.get_num_experts(0) - 1)
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "total_params": total,
            "trainable_params": trainable,
            "trainable_pct": (trainable / total * 100.0) if total else 0.0,
            "protected_experts": self._protected_experts,
        }


class Qwen2MoeAdapter(FusedTensorMoEAdapter):
    """Explicit Qwen2-MoE adapter (validated by integration tests)."""

    architecture = "qwen2_moe"


class MixtralAdapter(FusedTensorMoEAdapter):
    """Explicit Mixtral adapter (validated by integration tests)."""

    architecture = "mixtral"


def get_moe_adapter(model: nn.Module) -> MoEAdapter:
    """Detect the model architecture and return the appropriate adapter."""
    model_type = str(getattr(getattr(model, "config", None), "model_type", "") or "").lower()
    class_name = model.__class__.__name__.lower()

    if "qwen2_moe" in model_type or "qwen2moe" in class_name:
        return Qwen2MoeAdapter(model)
    if "mixtral" in model_type or "mixtral" in class_name:
        return MixtralAdapter(model)

    if FusedTensorMoEAdapter(model).get_all_moe_blocks():
        return FusedTensorMoEAdapter(model)
    if ModularMoEAdapter(model).get_all_moe_blocks():
        return ModularMoEAdapter(model)
    raise ValueError(f"Architecture not recognised as MoE-compatible: {model.__class__.__name__}.")


def restore_dynamic_routers(model: nn.Module, metadata: dict[str, Any]) -> MoEAdapter:
    """Restore ``DynamicRouterGate`` layers after ``from_pretrained``.

    Hugging Face reconstructs routers as ``nn.Linear`` from the updated config.
    The sidecar metadata records which rows were dynamic; we split the loaded
    weight back into frozen and trainable groups.
    """
    adapter = get_moe_adapter(model)
    blocks = adapter.get_all_moe_blocks()
    entries: dict[str, Any] = metadata.get("moe_blocks", {})
    for name, block in blocks:
        entry = entries.get(name)
        if not entry or entry.get("router_class") != "DynamicRouterGate":
            continue
        gate = getattr(block, "gate", None)
        if gate is None or isinstance(gate, DynamicRouterGate):
            continue
        old_rows = int(entry["old_rows"])
        weight = gate.weight.detach()
        bias = gate.bias.detach() if getattr(gate, "bias", None) is not None else None
        block.gate = DynamicRouterGate(
            old_weight=weight[:old_rows],
            new_row=weight[old_rows:],
            old_bias=bias[:old_rows] if bias is not None else None,
            new_bias=bias[old_rows:] if bias is not None else None,
        )
    return adapter


def load_pretrained_moe_model(
    path: str,
    model_class: Any | None = None,
    tokenizer: Any | None = None,
    allowed_roots: list[str] | None = None,
    **kwargs: Any,
) -> tuple[nn.Module, MoEAdapter, dict[str, Any], Any | None]:
    """Load a model, restore dynamic routers and return metadata.

    Only local files are read by default and remote code execution is disabled.
    """
    from transformers import AutoModelForCausalLM

    from dynamic_moe_system.security.paths import UnsafePathError, validate_checkpoint_path

    env_roots = os.getenv("DMOE_CHECKPOINT_ROOT")
    roots = allowed_roots or ([item for item in env_roots.split(os.pathsep) if item] if env_roots else None)
    if roots is None:
        raise UnsafePathError(
            "load_pretrained_moe_model requires allowed_roots or DMOE_CHECKPOINT_ROOT"
        )
    validate_checkpoint_path(path, allowed_roots=roots, must_exist=True)
    kwargs.setdefault("local_files_only", True)
    kwargs.setdefault("trust_remote_code", False)
    loader = model_class or AutoModelForCausalLM
    model = loader.from_pretrained(path, **kwargs)

    metadata_path = os.path.join(path, "moe_adapter.json")
    metadata: dict[str, Any] = {}
    if os.path.exists(metadata_path):
        with open(metadata_path, encoding="utf-8") as handle:
            metadata = json.load(handle)
    adapter = restore_dynamic_routers(model, metadata)

    if tokenizer is None:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                path, local_files_only=True, trust_remote_code=False
            )
        except Exception:
            tokenizer = None
    return model, adapter, metadata, tokenizer
