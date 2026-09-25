"""
MÓDULO: router_calibrator.py
DESCRIPCIÓN: Pérdida de balanceo dirigido para el enrutador MoE y puerta de confianza de inferencia.
OBJETIVO: Evitar inhibición, colapso de enrutamiento y derivación indiscriminada de tokens cotidianos.
"""

from typing import Optional, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicRouterLoss(nn.Module):
    """
    Función de pérdida dirigida para el Router en fases de neurogénesis:
    L_aux = lambda_target * ( (1/T) * sum(Softmax(x * W_g)[new]) - tau )^2
          + lambda_norm * max(0, ||W_g[new]||_2 - mu_old)^2

    Parámetros:
    - tau: Cobertura de activación objetivo sobre el dominio nuevo (por defecto 0.85).
    - lambda_target: Ponderación de la pérdida de activación objetivo (por defecto 0.5).
    - lambda_norm: Penalización por exceso de norma euclidiana del router (por defecto 0.1).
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
        router_logits: torch.Tensor,
        gate_weight: torch.Tensor,
        new_expert_idx: int,
    ) -> torch.Tensor:
        """
        Calcula la pérdida auxiliar dirigida.

        Args:
            router_logits: Logits emitidos por el router. Forma: [..., num_experts] o [batch, seq, num_experts].
            gate_weight: Matriz de pesos del router. Forma: [num_experts, hidden_dim].
            new_expert_idx: Índice del experto recién añadido.

        Returns:
            Pérdida escalar auxiliar diferenciable.
        """
        # Aplanar logits a forma [T, num_experts]
        flat_logits = router_logits.view(-1, router_logits.size(-1))
        probs = F.softmax(flat_logits, dim=-1)

        # 1. Cobertura objetivo sobre el nuevo experto: (1/T sum P(new) - tau)^2
        mean_activation_new = probs[:, new_expert_idx].mean()
        loss_target = (mean_activation_new - self.tau) ** 2

        # 2. Penalización de norma euclidiana frente a la media histórica mu_old
        num_experts = gate_weight.size(0)
        if num_experts > 1 and new_expert_idx > 0:
            # Calcular norma L2 de los expertos anteriores (sin gradiente)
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
    logits: torch.Tensor,
    new_expert_idx: int,
    delta_threshold: float = 0.25,
) -> torch.Tensor:
    """
    Puerta de confianza en inferencia:
    Si la diferencia entre el logit del nuevo experto y el valor máximo de los
    expertos antiguos no supera delta_threshold, enmascara el logit del nuevo experto
    con -1e9 para evitar que secuestre tokens fuera de su dominio de especialización.

    Args:
        logits: Logits de enrutamiento [..., num_experts].
        new_expert_idx: Índice del experto nuevo.
        delta_threshold: Margen mínimo de convicción para permitir activación.

    Returns:
        Tensor de logits calibrados.
    """
    gated_logits = logits.clone()
    num_experts = logits.size(-1)

    if num_experts <= 1 or new_expert_idx >= num_experts:
        return gated_logits

    # Logit del nuevo experto
    new_expert_logit = logits[..., new_expert_idx]

    # Máximo logit entre todos los demás expertos
    mask = torch.ones(num_experts, dtype=torch.bool, device=logits.device)
    mask[new_expert_idx] = False

    old_logits = logits[..., mask]
    max_old_logit = old_logits.max(dim=-1).values

    # Condición de enmascaramiento: new - max(old) <= delta_threshold
    unconfident = (new_expert_logit - max_old_logit) <= delta_threshold

    # Asignar -1e9 para anular la probabilidad en Softmax
    gated_logits[..., new_expert_idx] = torch.where(
        unconfident,
        torch.tensor(-1e9, device=logits.device, dtype=logits.dtype),
        new_expert_logit,
    )

    return gated_logits
