"""
MÓDULO: moe_consolidator.py
DESCRIPCIÓN: Telemetría de activación por token, poda de expertos obsoletos y fusión por vectores de tarea.
INVARIANTES:
1. Expertos fundacionales (0 y 1) son absolutamente intocables y no pueden ser podados ni mutados.
2. Liberación determinista de memoria (gc.collect y empty_cache).
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon, DynamicRouterGate


class MoEConsolidator:
    """
    Gestor del ciclo de vida y telemetría de expertos MoE.
    Monitorea el uso de cada experto, extirpa componentes subutilizados y fusiona redundancias.
    """

    def __init__(self, model: nn.Module, prune_threshold: float = 0.02) -> None:
        self.model = model
        self.prune_threshold = float(prune_threshold)
        # usage_counters: {layer_idx: torch.Tensor de forma [num_experts]}
        self.usage_counters: Dict[int, torch.Tensor] = {}
        self._init_telemetry()

    def _init_telemetry(self) -> None:
        """Inicializa los contadores de activación para cada capa MoE detectada."""
        blocks = DynamicMoESurgeon.find_moe_blocks(self.model)
        for layer_idx, (_, block) in enumerate(blocks):
            num_experts = len(block.experts)
            if layer_idx not in self.usage_counters or self.usage_counters[layer_idx].shape[0] != num_experts:
                self.usage_counters[layer_idx] = torch.zeros(num_experts, dtype=torch.float64)

    def record_routing(self, layer_idx: int, expert_indices: torch.Tensor) -> None:
        """
        Registra la activación de expertos para un lote de tokens.

        Args:
            layer_idx: Índice de la capa MoE.
            expert_indices: Tensor con los índices de expertos seleccionados (top-k tokens).
        """
        self._init_telemetry()
        if layer_idx not in self.usage_counters:
            return

        flat_indices = expert_indices.view(-1).cpu()
        counts = torch.bincount(flat_indices, minlength=self.usage_counters[layer_idx].shape[0])
        self.usage_counters[layer_idx] += counts[: self.usage_counters[layer_idx].shape[0]].to(torch.float64)

    def get_expert_frequencies(self, layer_idx: int) -> torch.Tensor:
        """Calcula la frecuencia relativa de activación de cada experto en la capa indicada."""
        self._init_telemetry()
        counters = self.usage_counters.get(layer_idx)
        if counters is None:
            return torch.tensor([])
        total = counters.sum().item()
        if total == 0:
            # Si no hay registros aún, distribución uniforme
            return torch.full_like(counters, 1.0 / len(counters))
        return counters / total

    def prune_expert(self, layer_idx: int, expert_idx: int) -> bool:
        """
        Elimina físicamente el módulo FFN de experts y extirpa la fila correspondiente
        en la matriz gate.weight, reconstruyendo el enrutador con (N-1) salidas.

        INVARIANTE CRÍTICO:
        Los expertos fundacionales (0 y 1) están permanentemente blindados.
        """
        if expert_idx < 2:
            raise ValueError(f"Violación de Invariante: El experto {expert_idx} es fundacional y no puede ser podado.")

        blocks = DynamicMoESurgeon.find_moe_blocks(self.model)
        if layer_idx < 0 or layer_idx >= len(blocks):
            raise IndexError(f"Índice de capa {layer_idx} fuera de rango.")

        _, block = blocks[layer_idx]
        experts: nn.ModuleList = block.experts
        gate = block.gate
        current_num_experts = len(experts)

        if expert_idx >= current_num_experts:
            raise IndexError(f"Índice de experto {expert_idx} excede el total ({current_num_experts}).")

        # 1. Extirpación física del experto en ModuleList
        del experts[expert_idx]

        # 2. Extirpación de la fila en gate.weight
        old_weight = gate.weight.data
        device = old_weight.device
        dtype = old_weight.dtype
        hidden_dim = old_weight.shape[1]

        new_weight = torch.cat([old_weight[:expert_idx], old_weight[expert_idx + 1:]], dim=0)

        has_bias = gate.bias is not None
        new_bias = None
        if has_bias:
            old_bias = gate.bias.data
            new_bias = torch.cat([old_bias[:expert_idx], old_bias[expert_idx + 1:]], dim=0)

        # 3. Reinstanciar router estándar con N - 1 salidas
        new_gate = nn.Linear(hidden_dim, current_num_experts - 1, bias=has_bias, device=device, dtype=dtype)
        new_gate.weight.data.copy_(new_weight)
        if has_bias and new_bias is not None:
            new_gate.bias.data.copy_(new_bias)

        block.gate = new_gate

        # 4. Actualizar contadores de telemetría para esta capa
        if layer_idx in self.usage_counters:
            old_c = self.usage_counters[layer_idx]
            self.usage_counters[layer_idx] = torch.cat([old_c[:expert_idx], old_c[expert_idx + 1:]], dim=0)

        # 5. Sincronizar configuraciones en el modelo
        if hasattr(self.model, "config"):
            config = self.model.config
            if hasattr(config, "num_local_experts"):
                config.num_local_experts = current_num_experts - 1
            if hasattr(config, "num_experts"):
                config.num_experts = current_num_experts - 1

        return True

    def merge_two_experts(self, layer_idx: int, idx_a: int, idx_b: int, alpha: float = 0.5) -> bool:
        """
        Interpola los pesos de dos módulos FFN: W_fused = alpha * W_A + (1 - alpha) * W_B.
        Interpola las filas del router correspondientes y elimina el experto B redundante.

        INVARIANTE CRÍTICO:
        Los expertos fundacionales 0 y 1 no pueden ser sobreescritos ni eliminados.
        Por tanto, idx_b debe ser >= 2, y si idx_a < 2, no se puede alterar el experto fundacional.
        Para preservar el aislamiento, la fusión se ejecuta entre expertos dinámicos (idx_a >= 2 y idx_b >= 2).
        """
        if idx_b < 2 or idx_a < 2:
            raise ValueError(
                f"Violación de Invariante: Fusión no permitida sobre expertos fundacionales (0 y 1). "
                f"idx_a={idx_a}, idx_b={idx_b}."
            )

        if idx_a == idx_b:
            raise ValueError("No se puede fusionar un experto consigo mismo.")

        # Asegurar orden para poda segura posterior
        target_idx, prune_idx = min(idx_a, idx_b), max(idx_a, idx_b)
        alpha_target = alpha if target_idx == idx_a else (1.0 - alpha)

        blocks = DynamicMoESurgeon.find_moe_blocks(self.model)
        _, block = blocks[layer_idx]
        experts: nn.ModuleList = block.experts

        # Si el router es un DynamicRouterGate, convertir a Linear canónico para manipulación directa
        if isinstance(block.gate, DynamicRouterGate):
            block.gate = block.gate.to_standard_linear()

        gate = block.gate
        expert_target = experts[target_idx]
        expert_prune = experts[prune_idx]

        # 1. Fusión de tensores FFN (Task-Vector Merging)
        with torch.no_grad():
            for (name_a, p_a), (name_b, p_b) in zip(
                expert_target.named_parameters(), expert_prune.named_parameters()
            ):
                p_a.data.copy_(alpha_target * p_a.data + (1.0 - alpha_target) * p_b.data)

            # 2. Fusión en el router
            w_gate = gate.weight.data
            w_gate[target_idx].copy_(alpha_target * w_gate[target_idx] + (1.0 - alpha_target) * w_gate[prune_idx])
            if gate.bias is not None:
                b_gate = gate.bias.data
                b_gate[target_idx].copy_(alpha_target * b_gate[target_idx] + (1.0 - alpha_target) * b_gate[prune_idx])

        # 3. Eliminar el experto redundante prune_idx
        self.prune_expert(layer_idx=layer_idx, expert_idx=prune_idx)
        return True

    def run_garbage_collection(self, max_allowed_experts: int = 8) -> Dict[str, Any]:
        """
        Recolector de basura neuronal y estabilizador de VRAM:
        - Fase 1: Poda de expertos dinámicos (índices >= 2) con frecuencia histórica < prune_threshold.
        - Fase 2: Si el número de expertos supera max_allowed_experts, calcula similitud coseno
                  en el router y fusiona el par con mayor solapamiento.
        - Fase 3: gc.collect() y vaciado de caché GPU.
        """
        self._init_telemetry()
        blocks = DynamicMoESurgeon.find_moe_blocks(self.model)
        pruned_count = 0
        merged_count = 0

        # FASE 1: Poda por telemetría baja (< prune_threshold)
        for layer_idx, (_, block) in enumerate(blocks):
            freqs = self.get_expert_frequencies(layer_idx)
            num_experts = len(block.experts)

            # Iterar en orden inverso para preservar índices al podar
            for exp_idx in range(num_experts - 1, 1, -1):
                if exp_idx < len(freqs) and freqs[exp_idx].item() < self.prune_threshold:
                    self.prune_expert(layer_idx=layer_idx, expert_idx=exp_idx)
                    pruned_count += 1

        # FASE 2: Fusión si se supera max_allowed_experts
        for layer_idx, (_, block) in enumerate(blocks):
            experts = block.experts
            gate = block.gate
            while len(experts) > max_allowed_experts and len(experts) > 2:
                # Calcular similitud coseno entre expertos dinámicos (>= 2)
                weights = gate.weight.data
                num_exp = len(experts)
                dynamic_indices = list(range(2, num_exp))

                if len(dynamic_indices) < 2:
                    break

                dyn_weights = weights[dynamic_indices]
                normed_weights = F.normalize(dyn_weights, p=2, dim=-1)
                sim_matrix = torch.matmul(normed_weights, normed_weights.t())

                # Anular diagonal
                sim_matrix.fill_diagonal_(-1.0)

                # Encontrar par con mayor similitud
                max_val, max_idx = sim_matrix.view(-1).max(dim=0)
                row = max_idx.item() // len(dynamic_indices)
                col = max_idx.item() % len(dynamic_indices)

                exp_a = dynamic_indices[row]
                exp_b = dynamic_indices[col]

                self.merge_two_experts(layer_idx=layer_idx, idx_a=exp_a, idx_b=exp_b, alpha=0.5)
                merged_count += 1

        # FASE 3: Vaciado de memoria
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "pruned_experts": pruned_count,
            "merged_experts": merged_count,
            "status": "success",
        }
