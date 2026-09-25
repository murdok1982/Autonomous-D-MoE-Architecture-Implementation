"""
MÓDULO: dynamic_moe_system/tensor_surgeon.py
DESCRIPCIÓN: Cirugía estructural en caliente e inyección de expertos en arquitecturas MoE.
INVARIANTE: Base Parameter Preservation (pesos base y expertos fundacionales 0 y 1 protegidos).
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import copy
import math
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F

from dynamic_moe_system.adapters import get_moe_adapter, MoEAdapter, ModularMoEAdapter, FusedTensorMoEAdapter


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


class DynamicMoESurgeon:
    """
    Cirujano de tensores MoE para expansión en caliente y gestión de gradientes.
    Compatible tanto con arquitecturas modulares (ModuleList) como con modelos
    de producción Hugging Face (Qwen2-MoE, Mixtral) mediante adaptadores explícitos.
    """

    @staticmethod
    def get_adapter(model: nn.Module) -> MoEAdapter:
        return get_moe_adapter(model)

    @staticmethod
    def find_moe_blocks(model: nn.Module) -> List[Tuple[str, nn.Module]]:
        """
        Localiza recursivamente todos los bloques MoE en el modelo inspeccionando
        módulos compatibles tanto modulares como empaquetados.
        """
        try:
            adapter = get_moe_adapter(model)
            return adapter.get_all_moe_blocks()
        except Exception:
            # Fallback manual de inspección
            blocks = []
            for name, module in model.named_modules():
                has_experts = hasattr(module, "experts")
                has_gate = hasattr(module, "gate") and hasattr(getattr(module, "gate"), "weight")
                if has_experts and has_gate:
                    blocks.append((name, module))
            return blocks

    @classmethod
    def expand_layers(cls, model: nn.Module) -> int:
        """
        Expande dimensionalmente el número de expertos N -> N+1 en todas las capas del modelo.
        Utiliza el adaptador adecuado garantizando inicialización ortopédica y estabilidad.
        """
        adapter = cls.get_adapter(model)
        return adapter.add_expert_all_layers()

    @classmethod
    def freeze_for_expansion(cls, model: nn.Module) -> Tuple[int, int, float]:
        """
        Aplica el aislamiento estricto de gradientes:
        - Congela todo el modelo base (requires_grad = False).
        - Descongela exclusivamente el nuevo experto y la nueva fila del router.
        - Retorna: (total_params, trainable_params, trainable_percentage).
        """
        adapter = cls.get_adapter(model)
        stats = adapter.freeze_base_experts(num_base_experts=2)
        return stats["total_params"], stats["trainable_params"], stats["trainable_pct"]

    @classmethod
    def compute_base_hash(cls, model: nn.Module) -> str:
        """Retorna el hash SHA-256 de los parámetros base congelados."""
        adapter = cls.get_adapter(model)
        return adapter.compute_base_parameter_hash()

    @classmethod
    def transactional_surgery(cls, model: nn.Module) -> Tuple[bool, int, str]:
        """
        Ejecuta la cirugía bajo modelo transaccional:
        BACKUP -> EXPAND -> VALIDATE -> COMMIT / ROLLBACK.
        Garantiza que el modelo nunca quede en un estado inconsistente.
        """
        # 1. Backup de state_dict
        backup = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        try:
            adapter = cls.get_adapter(model)
            new_idx = adapter.add_expert_all_layers()

            # 2. Validación de sanidad numérica (Dummy Forward Pass)
            device = next(model.parameters()).device
            cfg = getattr(model, "config", None)
            vocab_size = getattr(cfg, "vocab_size", 128)
            dummy_input = torch.randint(1, min(vocab_size, 100), (1, 4), device=device)

            model.eval()
            with torch.no_grad():
                out = model(dummy_input)
                logits = out.logits if hasattr(out, "logits") else out[0]
                if torch.isnan(logits).any() or torch.isinf(logits).any():
                    raise ValueError("Detección de NaN o Inf en logits tras la cirugía.")

            return True, new_idx, "Commit exitoso"
        except Exception as e:
            # 3. Rollback inmediato
            model.load_state_dict(backup)
            return False, -1, f"Rollback ejecutado por fallo: {str(e)}"
