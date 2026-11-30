"""
MÓDULO: dynamic_moe_system/tensor_surgeon.py
DESCRIPCIÓN: Cirugía estructural en caliente e inyección de expertos en arquitecturas MoE.
INVARIANTE: Base Parameter Preservation (pesos base y expertos fundacionales 0 y 1 protegidos).
"""

import torch
import torch.nn as nn

from dynamic_moe_system.adapters import (
    DynamicRouterGate,
    MoEAdapter,
    get_moe_adapter,
)

__all__ = ["DynamicMoESurgeon", "DynamicRouterGate"]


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
    def find_moe_blocks(model: nn.Module) -> list[tuple[str, nn.Module]]:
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
                has_gate = hasattr(module, "gate") and hasattr(module.gate, "weight")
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
    def freeze_for_expansion(cls, model: nn.Module) -> tuple[int, int, float]:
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
    def transactional_surgery(cls, model: nn.Module) -> tuple[bool, int, str]:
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
