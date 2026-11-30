"""Runtime discovery of MoE capabilities from an instantiated model.

No architecture is assumed.  The inspector reports what it actually finds and
marks unsupported operations instead of guessing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import torch.nn as nn

from dynamic_moe_system.adapters import FusedTensorMoEAdapter, ModularMoEAdapter, get_moe_adapter


@dataclass
class DiscoveredCapabilities:
    architecture: str
    adapter: str
    num_moe_layers: int
    experts_per_layer: list[int]
    top_k: int | None
    hidden_size: int | None
    intermediate_size: int | None
    router_types: list[str]
    weight_format: str
    dtypes: list[str]
    total_parameters: int
    expert_parameters: int
    supports_dynamic_surgery: bool
    supports_training: bool
    supports_inference: bool
    limitations: list[str] = field(default_factory=list)
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def discover_moe_capabilities(model: nn.Module) -> DiscoveredCapabilities:
    adapter = get_moe_adapter(model)
    blocks = adapter.get_all_moe_blocks()
    config = getattr(model, "config", None)
    num_layers = len(blocks)
    experts_per_layer = [adapter.get_num_experts(index) for index in range(num_layers)] if blocks else []
    router_types = [type(adapter.get_router(index)).__name__ for index in range(num_layers)]
    weight_format = "unknown"
    if blocks:
        experts = blocks[0][1].experts
        if isinstance(experts, nn.ModuleList):
            weight_format = "modular_modulelist"
        elif hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            weight_format = "fused_3d_tensors"
    top_k = None
    for attribute in ("num_experts_per_tok", "top_k", "num_selected_experts", "num_experts_per_token"):
        value = getattr(config, attribute, None)
        if isinstance(value, int):
            top_k = value
            break
    hidden_size = getattr(config, "hidden_size", None) or getattr(config, "d_model", None)
    intermediate_size: Any = getattr(config, "intermediate_size", None) or getattr(config, "moe_intermediate_size", None)
    dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    expert_parameters = 0
    experts_container: Any = None
    for _name, block in blocks:
        experts_container = getattr(block, "experts", None)
        if isinstance(experts_container, nn.ModuleList):
            expert_parameters += sum(parameter.numel() for parameter in experts_container.parameters())
        elif hasattr(experts_container, "gate_up_proj") and hasattr(experts_container, "down_proj"):
            expert_parameters += int(experts_container.gate_up_proj.numel() + experts_container.down_proj.numel())
    limitations: list[str] = []
    if not isinstance(adapter, (ModularMoEAdapter, FusedTensorMoEAdapter)):
        limitations.append("adapter_has_no_structural_surgery_implementation")
    if top_k is None:
        limitations.append("top_k_not_declared_in_config")
    if weight_format == "fused_3d_tensors":
        limitations.append("packed_tensor_slicing_may_invalidate_torch_compile_or_cuda_graphs")
    if not blocks:
        limitations.append("no_moe_blocks_detected")
    return DiscoveredCapabilities(
        architecture=type(model).__name__,
        adapter=type(adapter).__name__,
        num_moe_layers=num_layers,
        experts_per_layer=experts_per_layer,
        top_k=top_k,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        router_types=router_types,
        weight_format=weight_format,
        dtypes=dtypes,
        total_parameters=total_parameters,
        expert_parameters=expert_parameters,
        supports_dynamic_surgery=adapter.supports_dynamic_experts and bool(blocks),
        supports_training=any(parameter.requires_grad for parameter in model.parameters()),
        supports_inference=True,
        limitations=limitations,
        evidence={
            "num_blocks": num_layers,
            "configured_experts": getattr(config, "num_experts", None)
            or getattr(config, "num_local_experts", None),
        },
    )
