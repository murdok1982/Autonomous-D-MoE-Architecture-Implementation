"""Low-level, reversible access to expert tensors."""

from __future__ import annotations

from typing import Any, Iterator, cast

import torch
import torch.nn as nn

from dynamic_moe_system.adapters import MoEAdapter, SurgeryError


def layer_expert_tensors(
    adapter: MoEAdapter, layer_idx: int, expert_idx: int
) -> list[tuple[str, torch.Tensor]]:
    block = adapter.get_all_moe_blocks()[layer_idx][1]
    experts = cast(Any, block.experts)
    if isinstance(experts, nn.ModuleList):
        if expert_idx >= len(experts):
            raise IndexError(f"Expert {expert_idx} absent from layer {layer_idx}")
        return [(name, parameter) for name, parameter in experts[expert_idx].named_parameters()]
    if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
        if expert_idx >= int(experts.gate_up_proj.shape[0]):
            raise IndexError(f"Expert {expert_idx} absent from layer {layer_idx}")
        return [
            ("gate_up_proj", experts.gate_up_proj[expert_idx]),
            ("down_proj", experts.down_proj[expert_idx]),
        ]
    raise SurgeryError("Unsupported expert container")


def iter_all_layers(
    adapter: MoEAdapter, expert_idx: int
) -> Iterator[tuple[int, str, torch.Tensor]]:
    for layer_idx in range(len(adapter.get_all_moe_blocks())):
        for name, tensor in layer_expert_tensors(adapter, layer_idx, expert_idx):
            yield layer_idx, name, tensor


def snapshot_expert(adapter: MoEAdapter, expert_idx: int) -> dict[str, torch.Tensor]:
    snapshot: dict[str, torch.Tensor] = {}
    for layer_idx, name, tensor in iter_all_layers(adapter, expert_idx):
        snapshot[f"{layer_idx}.{name}"] = tensor.detach().clone()
    return snapshot


def restore_expert(adapter: MoEAdapter, expert_idx: int, snapshot: dict[str, torch.Tensor]) -> int:
    restored = 0
    for layer_idx, name, tensor in iter_all_layers(adapter, expert_idx):
        key = f"{layer_idx}.{name}"
        if key not in snapshot:
            raise KeyError(f"Snapshot missing {key}")
        with torch.no_grad():
            tensor.copy_(snapshot[key].to(device=tensor.device, dtype=tensor.dtype))
        restored += 1
    return restored


def copy_expert(
    adapter: MoEAdapter,
    source_idx: int,
    target_idx: int,
    noise_std: float = 0.0,
    seed: int | None = None,
) -> int:
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(seed)
    copied = 0
    for layer_idx in range(len(adapter.get_all_moe_blocks())):
        source = dict(layer_expert_tensors(adapter, layer_idx, source_idx))
        for name, target in layer_expert_tensors(adapter, layer_idx, target_idx):
            if name not in source:
                raise KeyError(f"Source expert lacks tensor {name}")
            value = source[name].detach().to(target.device, target.dtype)
            if noise_std > 0:
                noise = torch.randn(value.shape, generator=generator, dtype=value.dtype) * noise_std
                value = value + noise.to(value.device)
            with torch.no_grad():
                target.copy_(value)
            copied += 1
    return copied


def expert_relative_norm(adapter: MoEAdapter, expert_idx: int) -> float:
    total = 0.0
    for _layer, _name, tensor in iter_all_layers(adapter, expert_idx):
        total += float(tensor.detach().float().pow(2).sum().item())
    return total ** 0.5
