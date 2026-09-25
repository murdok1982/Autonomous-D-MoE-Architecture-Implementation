"""
MÓDULO: tensor_surgeon.py
DESCRIPCIÓN: Cirugía estructural en caliente e inyección de expertos en arquitecturas MoE.
INVARIANTE: Zero Catastrophic Forgetting (pesos base y expertos fundacionales 0 y 1 blindados).
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import copy
import math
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
        if has_bias and linear.bias is not None:
            linear.bias.data.copy_(self.bias.data)
        return linear


class DynamicMoESurgeon:
    """
    Cirujano de tensores MoE para expansión en caliente y gestión de gradientes.
    Compatible con arquitecturas tipo Qwen1.5-MoE, Mixtral y bloques MoE modulares.
    """

    @staticmethod
    def find_moe_blocks(model: nn.Module) -> List[Tuple[str, nn.Module]]:
        """
        Localiza recursivamente todos los bloques MoE en el modelo inspeccionando
        módulos que contengan 'experts' (ModuleList) y 'gate' (Linear / DynamicRouterGate).
        """
        moe_blocks: List[Tuple[str, nn.Module]] = []
        for name, module in model.named_modules():
            # Caso 1: Estructura directa con 'experts' y 'gate'
            has_experts = hasattr(module, "experts") and isinstance(getattr(module, "experts"), nn.ModuleList)
            has_gate = hasattr(module, "gate") and hasattr(getattr(module, "gate"), "weight")
            if has_experts and has_gate:
                moe_blocks.append((name, module))
            # Caso 2: Estructura Mixtral (block_sparse_moe) o Qwen MoE (mlp con experts y gate)
            elif hasattr(module, "block_sparse_moe"):
                bs_moe = getattr(module, "block_sparse_moe")
                if hasattr(bs_moe, "experts") and hasattr(bs_moe, "gate"):
                    moe_blocks.append((f"{name}.block_sparse_moe", bs_moe))
        return moe_blocks

    @classmethod
    def expand_layers(cls, model: nn.Module) -> int:
        """
        Recorre cada capa del Transformer e identifica el bloque MoE:
        1. Clona estructuralmente experts[0] para crear un nuevo expert[N].
        2. Inicializa los pesos del nuevo experto mediante Kaiming con ganancia atenuada (~0.1).
        3. Expande dimensionalmente el router (gate.weight) de (N, H) a (N+1, H) concatenando
           una fila con norma cuasi-nula (~0.005) mediante DynamicRouterGate.
        4. Actualiza atributos de configuración (num_local_experts / num_experts).
        5. Retorna el índice del nuevo experto (N).
        """
        moe_blocks = cls.find_moe_blocks(model)
        if not moe_blocks:
            raise ValueError("No se encontraron bloques MoE compatibles con atributos 'experts' y 'gate' en el modelo.")

        new_expert_idx: Optional[int] = None

        for name, block in moe_blocks:
            experts: nn.ModuleList = block.experts
            gate = block.gate
            current_num_experts = len(experts)

            if new_expert_idx is None:
                new_expert_idx = current_num_experts
            else:
                assert new_expert_idx == current_num_experts, (
                    f"Inconsistencia en número de expertos entre capas: {new_expert_idx} vs {current_num_experts}"
                )

            # 1. Clonación estructural de expert[0]
            new_expert = copy.deepcopy(experts[0])

            # 2. Inicialización Kaiming con ganancia reducida (0.1)
            for param_name, param in new_expert.named_parameters():
                if param.dim() > 1:
                    nn.init.kaiming_uniform_(param, a=math.sqrt(5))
                    param.data.mul_(0.1)
                elif param.dim() == 1:
                    nn.init.zeros_(param)

            # Mover nuevo experto al mismo dispositivo y tipo de datos
            device = next(experts[0].parameters()).device
            dtype = next(experts[0].parameters()).dtype
            new_expert.to(device=device, dtype=dtype)

            # Añadir nuevo experto a la lista
            experts.append(new_expert)

            # 3. Expansión dimensional del Router con aislamiento físico
            old_gate_weight = gate.weight.data
            hidden_dim = old_gate_weight.shape[1]

            # Fila ortopédica con norma controlada (~0.005)
            new_row = torch.randn(1, hidden_dim, device=device, dtype=dtype)
            current_norm = new_row.norm(p=2, keepdim=True) + 1e-8
            new_row = (new_row / current_norm) * 0.005

            has_bias = gate.bias is not None
            old_bias = gate.bias.data if has_bias else None
            new_bias = torch.zeros(1, device=device, dtype=dtype) if has_bias else None

            # Instanciar DynamicRouterGate con aislamiento físico de pesos
            new_gate = DynamicRouterGate(
                old_weight=old_gate_weight,
                new_row=new_row,
                old_bias=old_bias,
                new_bias=new_bias,
            )

            block.gate = new_gate

        # 4. Sincronizar configuraciones en el modelo
        if hasattr(model, "config"):
            config = model.config
            if hasattr(config, "num_local_experts"):
                config.num_local_experts = new_expert_idx + 1
            if hasattr(config, "num_experts"):
                config.num_experts = new_expert_idx + 1

        return new_expert_idx

    @classmethod
    def freeze_for_expansion(cls, model: nn.Module) -> Tuple[int, int, float]:
        """
        Aplica el aislamiento estricto de gradientes:
        - Congela todo el modelo (requires_grad = False).
        - Descongela exclusivamente el nuevo experto (experts[-1]) en cada capa MoE.
        - Descongela la nueva fila del router (new_weight en DynamicRouterGate).
        - Retorna: (total_params, trainable_params, trainable_percentage).
        """
        # 1. Congelar absolutamente todo el modelo
        for param in model.parameters():
            param.requires_grad = False

        moe_blocks = cls.find_moe_blocks(model)
        if not moe_blocks:
            raise ValueError("No se encontraron bloques MoE para descongelar.")

        for _, block in moe_blocks:
            # 2. Descongelar el último experto
            last_expert = block.experts[-1]
            for param in last_expert.parameters():
                param.requires_grad = True

            # 3. Descongelar el router (solo la última fila)
            gate = block.gate
            if isinstance(gate, DynamicRouterGate):
                gate.old_weight.requires_grad = False
                gate.new_weight.requires_grad = True
                if gate.new_bias is not None:
                    gate.new_bias.requires_grad = True
            elif hasattr(gate, "weight"):
                gate.weight.requires_grad = True
                last_row_idx = gate.weight.shape[0] - 1

                def make_hook(target_idx: int):
                    def hook(grad: torch.Tensor) -> torch.Tensor:
                        mask = torch.zeros_like(grad)
                        mask[target_idx] = 1.0
                        return grad * mask
                    return hook

                gate.weight.register_hook(make_hook(last_row_idx))

        # 4. Cálculo de parámetros
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        percentage = (trainable_params / total_params * 100.0) if total_params > 0 else 0.0

        return total_params, trainable_params, percentage
