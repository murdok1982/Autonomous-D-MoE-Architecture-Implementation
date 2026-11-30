"""
MÓDULO: dynamic_moe_system/moe_consolidator.py
DESCRIPCIÓN: Telemetría de activación por token, sistema de puntuación multifactorial de utilidad,
             poda prudente y fusión fundamentada de expertos redundantes.
INVARIANTES:
1. Expertos fundacionales (0 y 1) están permanentemente blindados (nunca podados ni mutados).
2. La poda evalúa tanto telemetría baja (< prune_threshold) como utilidad multifactorial.
3. Liberación determinista de memoria (gc.collect y empty_cache).
"""

import gc
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.adapters import DynamicRouterGate, get_moe_adapter
from dynamic_moe_system.config import UtilityConfig


class MoEConsolidator:
    """
    Gestor del ciclo de vida y telemetría multifactorial de expertos MoE.
    """

    def __init__(
        self,
        model: nn.Module,
        prune_threshold: float = 0.02,
        config: UtilityConfig | None = None,
    ) -> None:
        self.model = model
        self.config = config or UtilityConfig()
        self.prune_threshold = float(prune_threshold)
        self.config.prune_threshold = self.prune_threshold
        self.adapter = get_moe_adapter(model)

        self.usage_counters: dict[int, torch.Tensor] = {}
        self.confidence_accumulators: dict[int, torch.Tensor] = {}
        self.expert_domains: dict[int, str] = {0: "foundational_general", 1: "foundational_general"}

        self._init_telemetry()

    def _init_telemetry(self) -> None:
        blocks = self.adapter.get_all_moe_blocks()
        for layer_idx in range(len(blocks)):
            num_experts = self.adapter.get_num_experts(layer_idx)
            if layer_idx not in self.usage_counters or self.usage_counters[layer_idx].shape[0] != num_experts:
                self.usage_counters[layer_idx] = torch.zeros(num_experts, dtype=torch.float64)
                self.confidence_accumulators[layer_idx] = torch.zeros(num_experts, dtype=torch.float64)

    def record_routing(
        self,
        layer_idx: int,
        expert_indices: torch.Tensor,
        confidences: torch.Tensor | None = None,
    ) -> None:
        self._init_telemetry()
        if layer_idx not in self.usage_counters:
            return

        flat_indices = expert_indices.view(-1).cpu()
        max_idx = self.usage_counters[layer_idx].shape[0]
        valid_mask = (flat_indices >= 0) & (flat_indices < max_idx)
        valid_indices = flat_indices[valid_mask]

        counts = torch.bincount(valid_indices, minlength=max_idx)
        self.usage_counters[layer_idx] += counts[:max_idx].to(torch.float64)

        if confidences is not None:
            flat_conf = confidences.view(-1).cpu()
            for idx, c in zip(valid_indices, flat_conf[:len(valid_indices)], strict=False):
                self.confidence_accumulators[layer_idx][idx] += float(c.item())

    def get_expert_frequencies(self, layer_idx: int) -> torch.Tensor:
        self._init_telemetry()
        counters = self.usage_counters.get(layer_idx)
        if counters is None or counters.sum().item() == 0:
            n = self.adapter.get_num_experts(layer_idx)
            return torch.full((n,), 1.0 / n, dtype=torch.float64)
        return counters / counters.sum()

    def compute_expert_utility(
        self,
        layer_idx: int,
        expert_idx: int,
        validation_gain: float = 0.0,
        loss_reduction: float = 0.0,
    ) -> float:
        if expert_idx < 2:
            return 999.0  # Expertos fundacionales

        self._init_telemetry()
        freqs = self.get_expert_frequencies(layer_idx)
        activation = freqs[expert_idx].item() if expert_idx < len(freqs) else 0.0

        usage = self.usage_counters[layer_idx][expert_idx].item()
        conf_acc = self.confidence_accumulators[layer_idx][expert_idx].item()
        mean_conf = (conf_acc / max(usage, 1.0)) if usage > 0 else 0.5
        specialization = min(max(mean_conf, 0.0), 1.0)

        router = self.adapter.get_router(layer_idx)
        w_gate = router.weight.data
        normed = F.normalize(w_gate, p=2, dim=-1)
        sims = torch.matmul(normed[expert_idx : expert_idx + 1], normed.t()).view(-1)
        sims[expert_idx] = -1.0
        max_redundancy = max(0.0, sims.max().item())

        resource_cost = 0.1

        u = (
            self.config.weight_activation * activation
            + self.config.weight_loss_reduction * max(loss_reduction, 0.0)
            + self.config.weight_specialization * specialization
            + self.config.weight_validation_gain * max(validation_gain, 0.0)
            - self.config.weight_redundancy * max_redundancy
            - self.config.weight_resource_cost * resource_cost
        )
        return round(float(u), 5)

    def prune_expert(self, layer_idx: int, expert_idx: int) -> bool:
        if expert_idx < 2:
            raise ValueError(f"Violación de Invariante: El experto {expert_idx} es fundacional y no puede ser podado.")

        success = self.adapter.remove_expert(layer_idx, expert_idx)
        if success:
            if layer_idx in self.usage_counters:
                old_c = self.usage_counters[layer_idx]
                self.usage_counters[layer_idx] = torch.cat([old_c[:expert_idx], old_c[expert_idx + 1:]], dim=0)
                old_conf = self.confidence_accumulators[layer_idx]
                self.confidence_accumulators[layer_idx] = torch.cat(
                    [old_conf[:expert_idx], old_conf[expert_idx + 1:]], dim=0
                )
        return success

    def prune_expert_all_layers(self, expert_idx: int) -> bool:
        if expert_idx < 2:
            raise ValueError(f"Violación de Invariante: El experto {expert_idx} es fundacional.")
        return self.adapter.remove_expert_all_layers(expert_idx)

    def merge_two_experts(self, layer_idx: int, idx_a: int, idx_b: int, alpha: float = 0.5) -> bool:
        if idx_a < 2 or idx_b < 2:
            raise ValueError("Violación de Invariante: Fusión no permitida sobre expertos fundacionales (0 y 1).")
        if idx_a == idx_b:
            raise ValueError("No se puede fusionar un experto consigo mismo.")

        target_idx, prune_idx = min(idx_a, idx_b), max(idx_a, idx_b)
        alpha_target = alpha if target_idx == idx_a else (1.0 - alpha)

        blocks = self.adapter.get_all_moe_blocks()
        _, block = blocks[layer_idx]
        router = self.adapter.get_router(layer_idx)

        # Si el router es DynamicRouterGate, convertir a Linear para manipulación directa de datos
        if isinstance(block.gate, DynamicRouterGate):
            block.gate = block.gate.to_standard_linear()
            router = block.gate

        with torch.no_grad():
            w_gate = router.weight.data
            w_gate[target_idx].copy_(alpha_target * w_gate[target_idx] + (1.0 - alpha_target) * w_gate[prune_idx])
            if getattr(router, "bias", None) is not None and router.bias is not None:
                b_gate = router.bias.data
                b_gate[target_idx].copy_(alpha_target * b_gate[target_idx] + (1.0 - alpha_target) * b_gate[prune_idx])

            if hasattr(block, "experts") and isinstance(block.experts, nn.ModuleList):
                exp_target = block.experts[target_idx]
                exp_prune = block.experts[prune_idx]
                for (_na, pa), (_nb, pb) in zip(exp_target.named_parameters(), exp_prune.named_parameters(), strict=False):
                    pa.data.copy_(alpha_target * pa.data + (1.0 - alpha_target) * pb.data)
            elif hasattr(block, "experts") and hasattr(block.experts, "gate_up_proj"):
                experts = block.experts
                experts.gate_up_proj.data[target_idx].copy_(
                    alpha_target * experts.gate_up_proj.data[target_idx]
                    + (1.0 - alpha_target) * experts.gate_up_proj.data[prune_idx]
                )
                experts.down_proj.data[target_idx].copy_(
                    alpha_target * experts.down_proj.data[target_idx]
                    + (1.0 - alpha_target) * experts.down_proj.data[prune_idx]
                )

        self.prune_expert(layer_idx=layer_idx, expert_idx=prune_idx)
        return True

    def run_garbage_collection(
        self,
        max_allowed_experts: int = 8,
        protected_experts: Optional[set[int]] = None,
        validation_gains: Optional[Dict[int, float]] = None,
        loss_reductions: Optional[Dict[int, float]] = None,
    ) -> Dict[str, Any]:
        """Prune only when low activation *and* low multi-factor utility agree.

        A rarely activated expert can be essential for a specialised domain, so
        frequency alone is never sufficient.  Callers can protect experts
        explicitly or supply measured validation/loss contributions.
        """
        self._init_telemetry()
        blocks = self.adapter.get_all_moe_blocks()
        pruned_count = 0
        merged_count = 0
        prune_details: List[Dict[str, Any]] = []
        protected = protected_experts or set()
        gains = validation_gains or {}
        reductions = loss_reductions or {}

        # Phase 1: low activation + low utility.
        for layer_idx in range(len(blocks)):
            num_experts = self.adapter.get_num_experts(layer_idx)
            freqs = self.get_expert_frequencies(layer_idx)
            for exp_idx in range(num_experts - 1, 1, -1):
                if exp_idx in protected:
                    continue
                freq = freqs[exp_idx].item() if exp_idx < len(freqs) else 0.0
                if freq >= self.prune_threshold:
                    continue
                utility = self.compute_expert_utility(
                    layer_idx,
                    exp_idx,
                    validation_gain=gains.get(exp_idx, 0.0),
                    loss_reduction=reductions.get(exp_idx, 0.0),
                )
                if utility > self.config.prune_threshold:
                    # Low frequency but demonstrated value: keep it.
                    continue
                self.prune_expert(layer_idx=layer_idx, expert_idx=exp_idx)
                pruned_count += 1
                prune_details.append(
                    {
                        "layer": layer_idx,
                        "expert": exp_idx,
                        "frequency": round(freq, 6),
                        "utility": utility,
                    }
                )

        # Phase 2: cosine merge when capacity is exceeded.
        for layer_idx in range(len(blocks)):
            while self.adapter.get_num_experts(layer_idx) > max_allowed_experts:
                num_exp = self.adapter.get_num_experts(layer_idx)
                dynamic_indices = list(range(2, num_exp))
                if len(dynamic_indices) < 2:
                    break

                router = self.adapter.get_router(layer_idx)
                weights = router.weight.data[dynamic_indices]
                normed = F.normalize(weights, p=2, dim=-1)
                sim_matrix = torch.matmul(normed, normed.t())
                sim_matrix.fill_diagonal_(-1.0)

                _max_val, max_idx = sim_matrix.view(-1).max(dim=0)
                row = int(max_idx.item()) // len(dynamic_indices)
                col = int(max_idx.item()) % len(dynamic_indices)

                exp_a = dynamic_indices[row]
                exp_b = dynamic_indices[col]

                self.merge_two_experts(layer_idx=layer_idx, idx_a=exp_a, idx_b=exp_b, alpha=0.5)
                merged_count += 1

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "pruned_experts": pruned_count,
            "merged_experts": merged_count,
            "prune_details": prune_details,
            "protected_experts": sorted(protected),
            "status": "success",
        }
