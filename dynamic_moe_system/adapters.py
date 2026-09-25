"""
MÓDULO: dynamic_moe_system/adapters.py
DESCRIPCIÓN: Sistema formal de adaptadores MoE (MoEAdapter) para desacoplar la cirugía
             de modelos sintéticos modulares y modelos reales Hugging Face (Qwen2Moe, Mixtral).
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple, Any, Union
import copy
import math
import hashlib
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicRouterGate(nn.Module):
    """
    Capa de enrutamiento lineal con aislamiento físico estricto de tensores.
    Mantiene old_weight permanentemente blindado (requires_grad=False)
    y new_weight entrenable (requires_grad=True).
    Garantiza compatibilidad total con state_dict ('weight', 'bias') y protege
    los expertos antiguos de weight_decay o perturbaciones del optimizador.
    """

    def __init__(
        self,
        old_weight: torch.Tensor,
        new_row: torch.Tensor,
        old_bias: Optional[torch.Tensor] = None,
        new_bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.old_weight = nn.Parameter(old_weight.detach().clone(), requires_grad=False)
        self.new_weight = nn.Parameter(new_row.detach().clone(), requires_grad=True)
        self.in_features = old_weight.shape[1]
        self.out_features = old_weight.shape[0] + 1

        if old_bias is not None:
            self.old_bias = nn.Parameter(old_bias.detach().clone(), requires_grad=False)
            nb = new_bias if new_bias is not None else torch.zeros(1, device=old_bias.device, dtype=old_bias.dtype)
            self.new_bias = nn.Parameter(nb.detach().clone(), requires_grad=True)
        else:
            self.register_parameter("old_bias", None)
            self.register_parameter("new_bias", None)

    @property
    def weight(self) -> torch.Tensor:
        return torch.cat([self.old_weight, self.new_weight], dim=0)

    @property
    def bias(self) -> Optional[torch.Tensor]:
        if self.old_bias is None:
            return None
        return torch.cat([self.old_bias, self.new_bias], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def _save_to_state_dict(self, destination: Dict[str, Any], prefix: str, keep_vars: bool) -> None:
        w = self.weight if keep_vars else self.weight.detach()
        destination[prefix + "weight"] = w
        if self.bias is not None:
            b = self.bias if keep_vars else self.bias.detach()
            destination[prefix + "bias"] = b

    def to_standard_linear(self) -> nn.Linear:
        """Convierte la puerta a un nn.Linear estándar preservando todos los pesos."""
        has_bias = self.bias is not None
        linear = nn.Linear(
            self.in_features,
            self.out_features,
            bias=has_bias,
            device=self.old_weight.device,
            dtype=self.old_weight.dtype,
        )
        linear.weight.data.copy_(self.weight.data)
        if has_bias and linear.bias is not None and self.bias is not None:
            linear.bias.data.copy_(self.bias.data)
        return linear


class MoEAdapter(ABC):
    """
    Clase base abstracta para la interacción con arquitecturas Mixture-of-Experts.
    Desacopla la lógica interna del modelo (ModuleList vs 3D Fused Tensors).
    """

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @abstractmethod
    def get_all_moe_blocks(self) -> List[Tuple[str, nn.Module]]:
        """Retorna una lista con el nombre jerárquico y el módulo MoE de cada capa."""
        pass

    @abstractmethod
    def get_num_experts(self, layer_idx: int) -> int:
        """Retorna el número de expertos actual en la capa especificada."""
        pass

    @abstractmethod
    def get_router(self, layer_idx: int) -> nn.Module:
        """Retorna el módulo router (gate) de la capa especificada."""
        pass

    @abstractmethod
    def get_experts(self, layer_idx: int) -> Any:
        """Retorna la colección o contenedor de expertos de la capa."""
        pass

    @abstractmethod
    def add_expert(self, layer_idx: int) -> int:
        """Añade un nuevo experto a la capa especificada y retorna su índice."""
        pass

    def add_expert_all_layers(self) -> int:
        """Añade un nuevo experto en todas las capas MoE de manera sincrónica."""
        blocks = self.get_all_moe_blocks()
        if not blocks:
            raise ValueError("No se encontraron bloques MoE en el modelo.")
        new_indices = [self.add_expert(i) for i in range(len(blocks))]
        assert len(set(new_indices)) == 1, f"Inconsistencia en índices creados: {new_indices}"
        return new_indices[0]

    @abstractmethod
    def remove_expert(self, layer_idx: int, expert_idx: int) -> bool:
        """Elimina el experto especificado en la capa indicada."""
        pass

    def remove_expert_all_layers(self, expert_idx: int) -> bool:
        """Elimina el experto especificado en todas las capas MoE."""
        blocks = self.get_all_moe_blocks()
        for i in range(len(blocks)):
            self.remove_expert(i, expert_idx)
        return True

    @abstractmethod
    def freeze_base_experts(self, num_base_experts: int = 2) -> Dict[str, Any]:
        """
        Congela los expertos base (0..num_base_experts-1) y habilita gradientes exclusivamente
        para el experto nuevo y su fila correspondiente en el router.
        """
        pass

    def get_model_config(self) -> Any:
        """Retorna la configuración del modelo."""
        return getattr(self.model, "config", None)

    def save_model(self, path: str) -> None:
        """Persiste el modelo y configuración."""
        os.makedirs(path, exist_ok=True)
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(path, safe_serialization=True)
        else:
            torch.save(self.model.state_dict(), os.path.join(path, "model.pt"))

    def compute_base_parameter_hash(self) -> str:
        """
        Calcula un hash SHA-256 determinista de todos los parámetros congelados (base).
        Sirve para certificar formalmente Base Parameter Preservation.
        """
        hasher = hashlib.sha256()
        with torch.no_grad():
            for name, param in sorted(self.model.named_parameters()):
                if not param.requires_grad:
                    t_bytes = param.detach().cpu().to(torch.float32).numpy().tobytes()
                    hasher.update(name.encode("utf-8"))
                    hasher.update(t_bytes)
        return hasher.hexdigest()


class ModularMoEAdapter(MoEAdapter):
    """
    Adaptador para modelos MoE clásicos o sintéticos donde 'experts' es un nn.ModuleList.
    """

    def get_all_moe_blocks(self) -> List[Tuple[str, nn.Module]]:
        blocks = []
        for name, module in self.model.named_modules():
            has_experts = hasattr(module, "experts") and isinstance(getattr(module, "experts"), nn.ModuleList)
            has_gate = hasattr(module, "gate") and hasattr(getattr(module, "gate"), "weight")
            if has_experts and has_gate:
                blocks.append((name, module))
        return blocks

    def get_num_experts(self, layer_idx: int) -> int:
        blocks = self.get_all_moe_blocks()
        return len(blocks[layer_idx][1].experts)

    def get_router(self, layer_idx: int) -> nn.Module:
        blocks = self.get_all_moe_blocks()
        return blocks[layer_idx][1].gate

    def get_experts(self, layer_idx: int) -> nn.ModuleList:
        blocks = self.get_all_moe_blocks()
        return blocks[layer_idx][1].experts

    def add_expert(self, layer_idx: int) -> int:
        blocks = self.get_all_moe_blocks()
        _, block = blocks[layer_idx]
        experts: nn.ModuleList = block.experts
        gate = block.gate
        current_num = len(experts)

        # 1. Clonar estructura del experto 0
        new_expert = copy.deepcopy(experts[0])

        # 2. Inicializar con Kaiming atenuado (~0.1)
        for param in new_expert.parameters():
            if param.dim() > 1:
                nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                param.data.mul_(0.1)
            elif param.dim() == 1:
                nn.init.zeros_(param)

        device = next(experts[0].parameters()).device
        dtype = next(experts[0].parameters()).dtype
        new_expert.to(device=device, dtype=dtype)
        experts.append(new_expert)

        # 3. Expandir router con aislamiento físico de parámetros (DynamicRouterGate)
        old_w = gate.weight.data
        hidden_dim = old_w.shape[1]
        new_row = torch.randn(1, hidden_dim, device=device, dtype=dtype)
        new_row = (new_row / (new_row.norm(p=2, keepdim=True) + 1e-8)) * 0.005

        has_bias = getattr(gate, "bias", None) is not None
        new_bias = None
        old_b = gate.bias.data if has_bias else None
        if has_bias and old_b is not None:
            new_bias = torch.zeros(1, device=device, dtype=dtype)

        new_gate = DynamicRouterGate(
            old_weight=old_w,
            new_row=new_row,
            old_bias=old_b if has_bias else None,
            new_bias=new_bias,
        )

        block.gate = new_gate

        # Actualizar config
        cfg = self.get_model_config()
        if cfg:
            if hasattr(cfg, "num_experts"):
                cfg.num_experts = current_num + 1
            if hasattr(cfg, "num_local_experts"):
                cfg.num_local_experts = current_num + 1

        return current_num

    def remove_expert(self, layer_idx: int, expert_idx: int) -> bool:
        if expert_idx < 2:
            raise ValueError(f"Experto {expert_idx} es fundacional y no puede eliminarse.")

        blocks = self.get_all_moe_blocks()
        _, block = blocks[layer_idx]
        experts: nn.ModuleList = block.experts
        gate = block.gate
        current_num = len(experts)

        del experts[expert_idx]

        old_w = gate.weight.data
        device = old_w.device
        dtype = old_w.dtype
        hidden_dim = old_w.shape[1]

        new_w = torch.cat([old_w[:expert_idx], old_w[expert_idx + 1:]], dim=0)
        has_bias = getattr(gate, "bias", None) is not None
        new_bias = None
        if has_bias and gate.bias is not None:
            old_b = gate.bias.data
            new_bias = torch.cat([old_b[:expert_idx], old_b[expert_idx + 1:]], dim=0)

        new_gate = nn.Linear(hidden_dim, current_num - 1, bias=has_bias, device=device, dtype=dtype)
        new_gate.weight.data.copy_(new_w)
        if has_bias and new_bias is not None:
            new_gate.bias.data.copy_(new_bias)

        block.gate = new_gate

        cfg = self.get_model_config()
        if cfg:
            if hasattr(cfg, "num_experts"):
                cfg.num_experts = current_num - 1
            if hasattr(cfg, "num_local_experts"):
                cfg.num_local_experts = current_num - 1

        return True

    def freeze_base_experts(self, num_base_experts: int = 2) -> Dict[str, Any]:
        for param in self.model.parameters():
            param.requires_grad = False

        blocks = self.get_all_moe_blocks()
        for _, block in blocks:
            last_expert = block.experts[-1]
            for p in last_expert.parameters():
                p.requires_grad = True

            gate = block.gate
            if isinstance(gate, DynamicRouterGate):
                gate.old_weight.requires_grad = False
                gate.new_weight.requires_grad = True
                if gate.new_bias is not None:
                    gate.new_bias.requires_grad = True
            elif hasattr(gate, "weight"):
                gate.weight.requires_grad = True
                target_idx = gate.weight.shape[0] - 1

                def make_hook(idx: int):
                    def hook(grad: torch.Tensor) -> torch.Tensor:
                        mask = torch.zeros_like(grad)
                        mask[idx] = 1.0
                        return grad * mask
                    return hook

                gate.weight.register_hook(make_hook(target_idx))
                if getattr(gate, "bias", None) is not None and gate.bias is not None:
                    gate.bias.requires_grad = True
                    gate.bias.register_hook(make_hook(target_idx))

        total_p = sum(p.numel() for p in self.model.parameters())
        trainable_p = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "total_params": total_p,
            "trainable_params": trainable_p,
            "trainable_pct": (trainable_p / total_p * 100.0) if total_p > 0 else 0.0,
        }


class FusedTensorMoEAdapter(MoEAdapter):
    """
    Adaptador universal para arquitecturas MoE de Hugging Face con tensores 3D empaquetados
    (Qwen2-MoE, Mixtral).
    """

    def get_all_moe_blocks(self) -> List[Tuple[str, nn.Module]]:
        blocks = []
        for name, module in self.model.named_modules():
            has_experts_fused = (
                hasattr(module, "experts")
                and hasattr(getattr(module, "experts"), "gate_up_proj")
                and hasattr(getattr(module, "experts"), "down_proj")
            )
            has_gate = hasattr(module, "gate") and hasattr(getattr(module, "gate"), "weight")
            if has_experts_fused and has_gate:
                blocks.append((name, module))
        return blocks

    def get_num_experts(self, layer_idx: int) -> int:
        blocks = self.get_all_moe_blocks()
        return blocks[layer_idx][1].gate.weight.shape[0]

    def get_router(self, layer_idx: int) -> nn.Module:
        blocks = self.get_all_moe_blocks()
        return blocks[layer_idx][1].gate

    def get_experts(self, layer_idx: int) -> Any:
        blocks = self.get_all_moe_blocks()
        return blocks[layer_idx][1].experts

    def add_expert(self, layer_idx: int) -> int:
        blocks = self.get_all_moe_blocks()
        _, block = blocks[layer_idx]
        experts = block.experts
        gate = block.gate

        current_num = gate.weight.shape[0]
        device = gate.weight.device
        dtype = gate.weight.dtype

        # 1. Expandir gate_up_proj [num_experts, 2 * intermediate, hidden]
        old_gup = experts.gate_up_proj.data
        _, gup_dim1, gup_dim2 = old_gup.shape
        new_gup_slice = torch.randn(1, gup_dim1, gup_dim2, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(new_gup_slice, a=math.sqrt(5))
        new_gup_slice.mul_(0.1)
        expanded_gup = torch.cat([old_gup, new_gup_slice], dim=0)
        experts.gate_up_proj = nn.Parameter(expanded_gup)

        # 2. Expandir down_proj [num_experts, hidden, intermediate]
        old_down = experts.down_proj.data
        _, down_dim1, down_dim2 = old_down.shape
        new_down_slice = torch.randn(1, down_dim1, down_dim2, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(new_down_slice, a=math.sqrt(5))
        new_down_slice.mul_(0.1)
        expanded_down = torch.cat([old_down, new_down_slice], dim=0)
        experts.down_proj = nn.Parameter(expanded_down)

        if hasattr(experts, "num_experts"):
            experts.num_experts = current_num + 1

        # 3. Expandir router preservando el módulo gate original
        old_gw = gate.weight.data
        hidden_dim = old_gw.shape[1]
        new_row = torch.randn(1, hidden_dim, device=device, dtype=dtype)
        new_row = (new_row / (new_row.norm(p=2, keepdim=True) + 1e-8)) * 0.005
        expanded_gw = torch.cat([old_gw, new_row], dim=0)
        gate.weight = nn.Parameter(expanded_gw)

        has_bias = getattr(gate, "bias", None) is not None
        if has_bias and gate.bias is not None:
            old_b = gate.bias.data
            expanded_b = torch.cat([old_b, torch.zeros(1, device=device, dtype=dtype)], dim=0)
            gate.bias = nn.Parameter(expanded_b)

        if hasattr(gate, "num_experts"):
            gate.num_experts = current_num + 1

        # 4. Sincronizar configuraciones en el modelo
        cfg = self.get_model_config()
        if cfg:
            if hasattr(cfg, "num_experts"):
                cfg.num_experts = current_num + 1
            if hasattr(cfg, "num_local_experts"):
                cfg.num_local_experts = current_num + 1

        return current_num

    def remove_expert(self, layer_idx: int, expert_idx: int) -> bool:
        if expert_idx < 2:
            raise ValueError(f"Experto {expert_idx} es fundacional y no puede eliminarse.")

        blocks = self.get_all_moe_blocks()
        _, block = blocks[layer_idx]
        experts = block.experts
        gate = block.gate

        current_num = gate.weight.shape[0]

        # 1. Extirpar slice en gate_up_proj y down_proj
        old_gup = experts.gate_up_proj.data
        new_gup = torch.cat([old_gup[:expert_idx], old_gup[expert_idx + 1:]], dim=0)
        experts.gate_up_proj = nn.Parameter(new_gup)

        old_down = experts.down_proj.data
        new_down = torch.cat([old_down[:expert_idx], old_down[expert_idx + 1:]], dim=0)
        experts.down_proj = nn.Parameter(new_down)

        if hasattr(experts, "num_experts"):
            experts.num_experts = current_num - 1

        # 2. Extirpar fila en router
        old_gw = gate.weight.data
        new_gw = torch.cat([old_gw[:expert_idx], old_gw[expert_idx + 1:]], dim=0)
        gate.weight = nn.Parameter(new_gw)

        has_bias = getattr(gate, "bias", None) is not None
        if has_bias and gate.bias is not None:
            old_b = gate.bias.data
            new_b = torch.cat([old_b[:expert_idx], old_b[expert_idx + 1:]], dim=0)
            gate.bias = nn.Parameter(new_b)

        if hasattr(gate, "num_experts"):
            gate.num_experts = current_num - 1

        # 3. Sincronizar configuraciones
        cfg = self.get_model_config()
        if cfg:
            if hasattr(cfg, "num_experts"):
                cfg.num_experts = current_num - 1
            if hasattr(cfg, "num_local_experts"):
                cfg.num_local_experts = current_num - 1

        return True

    def freeze_base_experts(self, num_base_experts: int = 2) -> Dict[str, Any]:
        for p in self.model.parameters():
            p.requires_grad = False

        blocks = self.get_all_moe_blocks()
        for _, block in blocks:
            experts = block.experts
            gate = block.gate
            last_idx = gate.weight.shape[0] - 1

            experts.gate_up_proj.requires_grad = True
            experts.down_proj.requires_grad = True

            def make_slice_hook(target_i: int):
                def hook(grad: torch.Tensor) -> torch.Tensor:
                    mask = torch.zeros_like(grad)
                    mask[target_i] = 1.0
                    return grad * mask
                return hook

            experts.gate_up_proj.register_hook(make_slice_hook(last_idx))
            experts.down_proj.register_hook(make_slice_hook(last_idx))

            gate.weight.requires_grad = True

            def make_row_hook(target_i: int):
                def hook(grad: torch.Tensor) -> torch.Tensor:
                    mask = torch.zeros_like(grad)
                    mask[target_i] = 1.0
                    return grad * mask
                return hook

            gate.weight.register_hook(make_row_hook(last_idx))
            if getattr(gate, "bias", None) is not None and gate.bias is not None:
                gate.bias.requires_grad = True
                gate.bias.register_hook(make_row_hook(last_idx))

        total_p = sum(p.numel() for p in self.model.parameters())
        trainable_p = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return {
            "total_params": total_p,
            "trainable_params": trainable_p,
            "trainable_pct": (trainable_p / total_p * 100.0) if total_p > 0 else 0.0,
        }


class Qwen2MoeAdapter(FusedTensorMoEAdapter):
    """Adaptador específico para Qwen2-MoE (Hugging Face)."""
    pass


class MixtralAdapter(FusedTensorMoEAdapter):
    """Adaptador específico para Mixtral (Hugging Face)."""
    pass


def get_moe_adapter(model: nn.Module) -> MoEAdapter:
    """
    Fábrica universal que detecta la arquitectura del modelo y retorna el adaptador apropiado.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", "").lower()
    class_name = model.__class__.__name__.lower()

    if "qwen2_moe" in model_type or "qwen2moe" in class_name:
        return Qwen2MoeAdapter(model)
    elif "mixtral" in model_type or "mixtral" in class_name:
        return MixtralAdapter(model)

    fused_blocks = FusedTensorMoEAdapter(model).get_all_moe_blocks()
    if fused_blocks:
        return FusedTensorMoEAdapter(model)

    modular_blocks = ModularMoEAdapter(model).get_all_moe_blocks()
    if modular_blocks:
        return ModularMoEAdapter(model)

    raise ValueError(
        f"Arquitectura no reconocida como compatible con MoE: {model.__class__.__name__}."
    )
