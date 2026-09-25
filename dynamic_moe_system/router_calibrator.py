"""
MÓDULO: dynamic_moe_system/router_calibrator.py
DESCRIPCIÓN: Pérdida de balanceo dirigido para el enrutador MoE, puerta de confianza
             y telemetría métrica de dispersión / especialización de enrutamiento.
"""

from typing import Optional, Union, Dict, List, Any
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicRouterLoss(nn.Module):
    """
    Función de pérdida dirigida para el Router en fases de neurogénesis:
    L_aux = lambda_target * ( (1/T) * sum(Softmax(x * W_g)[new]) - tau )^2
          + lambda_norm * max(0, ||W_g[new]||_2 - mu_old)^2

    Permite calibración experimental con valores configurables de tau (0.50, 0.65, 0.75, 0.85, 0.95).
    """

    def __init__(
        self,
        tau: float = 0.85,
        lambda_target: float = 0.5,
        lambda_norm: float = 0.1,
    ) -> None:
        super().__init__()
        self.tau = float(tau)
        self.lambda_target = float(lambda_target)
        self.lambda_norm = float(lambda_norm)

    def forward(
        self,
        router_logits: Any,
        gate_weight: torch.Tensor,
        new_expert_idx: int,
    ) -> torch.Tensor:
        """Calcula la pérdida auxiliar dirigida."""
        if isinstance(router_logits, (tuple, list)):
            router_logits = router_logits[0]

        flat_logits = router_logits.view(-1, router_logits.size(-1))
        probs = F.softmax(flat_logits, dim=-1)

        # 1. Cobertura objetivo sobre el nuevo experto: (1/T sum P(new) - tau)^2
        mean_activation_new = probs[:, new_expert_idx].mean()
        loss_target = (mean_activation_new - self.tau) ** 2

        # 2. Penalización de norma euclidiana frente a la media previa mu_old
        num_experts = gate_weight.size(0)
        if num_experts > 1 and new_expert_idx > 0:
            old_rows = torch.cat([gate_weight[:new_expert_idx], gate_weight[new_expert_idx + 1:]], dim=0)
            mu_old = old_rows.norm(p=2, dim=-1).mean().detach()
        else:
            mu_old = torch.tensor(1.0, device=gate_weight.device, dtype=gate_weight.dtype)

        norm_new = gate_weight[new_expert_idx].norm(p=2)
        excess_norm = torch.clamp(norm_new - mu_old, min=0.0)
        loss_norm = excess_norm ** 2

        total_loss = (self.lambda_target * loss_target) + (self.lambda_norm * loss_norm)
        return total_loss


def apply_confidence_gate(
    logits: Any,
    new_expert_idx: int,
    delta_threshold: float = 0.25,
) -> torch.Tensor:
    """
    Puerta de confianza en inferencia:
    Si la diferencia entre el logit del nuevo experto y el valor máximo de los
    expertos antiguos no supera delta_threshold, enmascara el logit del nuevo experto
    con -1e9 para evitar que secuestre tokens fuera de su dominio de especialización.
    """
    if isinstance(logits, (tuple, list)):
        logits = logits[0]

    gated_logits = logits.clone()
    num_experts = logits.size(-1)

    if num_experts <= 1 or new_expert_idx >= num_experts:
        return gated_logits

    new_expert_logit = logits[..., new_expert_idx]

    mask = torch.ones(num_experts, dtype=torch.bool, device=logits.device)
    mask[new_expert_idx] = False

    old_logits = logits[..., mask]
    max_old_logit = old_logits.max(dim=-1).values

    unconfident = (new_expert_logit - max_old_logit) <= delta_threshold

    gated_logits[..., new_expert_idx] = torch.where(
        unconfident,
        torch.tensor(-1e9, device=logits.device, dtype=logits.dtype),
        new_expert_logit,
    )

    return gated_logits


def compute_router_metrics(router_logits: Any) -> Dict[str, float]:
    """
    Calcula métricas rigurosas y medibles del comportamiento de enrutamiento:
    - Entropía de Shannon (dispersión)
    - Confianza media (max prob)
    - Utilización de expertos (% de expertos con prob > 1/N)
    - Balance de carga (coeficiente de variación)
    - Especialización (ratio max / media)
    """
    if isinstance(router_logits, (tuple, list)):
        router_logits = router_logits[0]

    flat_logits = router_logits.view(-1, router_logits.size(-1)).detach()
    probs = F.softmax(flat_logits, dim=-1)
    num_experts = probs.size(-1)

    # 1. Entropía de Shannon media por token
    entropy_per_token = -(probs * torch.log(probs + 1e-9)).sum(dim=-1)
    mean_entropy = entropy_per_token.mean().item()

    # 2. Confianza media (probabilidad del experto top-1)
    max_prob, _ = probs.max(dim=-1)
    mean_confidence = max_prob.mean().item()

    # 3. Asignación acumulada por experto
    expert_load = probs.mean(dim=0)  # [num_experts]
    uniform_prob = 1.0 / num_experts

    # Utilización: fracción de expertos que reciben al menos el 50% de la carga uniforme
    active_experts = (expert_load > (uniform_prob * 0.5)).sum().item()
    utilization_pct = (active_experts / num_experts) * 100.0

    # 4. Desbalance de carga: Coeficiente de variación (std / mean)
    std_load = expert_load.std().item() if num_experts > 1 else 0.0
    cv_load = (std_load / (expert_load.mean().item() + 1e-8))

    # 5. Especialización: Max load frente a la media
    specialization_ratio = (expert_load.max().item() / (uniform_prob + 1e-8))

    return {
        "router_entropy": round(mean_entropy, 4),
        "routing_confidence": round(mean_confidence, 4),
        "expert_utilization_pct": round(utilization_pct, 2),
        "load_imbalance_cv": round(cv_load, 4),
        "specialization_ratio": round(specialization_ratio, 4),
    }
