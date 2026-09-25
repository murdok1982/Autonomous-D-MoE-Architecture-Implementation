"""
TESTS DE INTEGRACIÓN CON MODELO REAL MoE (HUGGING FACE): tests/test_real_moe_adapter.py
Valida la compatibilidad de producción con transformers.models.qwen2_moe.Qwen2MoeForCausalLM.
"""

import pytest
import torch
import torch.nn as nn
from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

from dynamic_moe_system.adapters import get_moe_adapter, Qwen2MoeAdapter, FusedTensorMoEAdapter


def test_real_qwen2_moe_adapter_discovery_and_surgery():
    # 1. Instanciar configuración real de Qwen2-MoE
    cfg = Qwen2MoeConfig(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=64,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=128,
    )
    model = Qwen2MoeForCausalLM(cfg)

    # 2. Detección automática del adaptador especializado
    adapter = get_moe_adapter(model)
    assert isinstance(adapter, (Qwen2MoeAdapter, FusedTensorMoEAdapter))
    assert adapter.get_num_experts(0) == 4

    # 3. Expansión dimensional sobre tensores 3D empaquetados
    new_idx = adapter.add_expert_all_layers()
    assert new_idx == 4
    assert adapter.get_num_experts(0) == 5

    # Comprobar que gate_up_proj y down_proj se expandieron correctamente
    exp = adapter.get_experts(0)
    assert exp.gate_up_proj.shape[0] == 5
    assert exp.down_proj.shape[0] == 5
    assert adapter.get_router(0).weight.shape[0] == 5

    # 4. Inferencia funcional en forward pass
    dummy_input = torch.randint(1, 100, (1, 4))
    model.eval()
    with torch.no_grad():
        out = model(dummy_input)
        assert out.logits.shape == (1, 4, 128)
        assert not torch.isnan(out.logits).any()

    # 5. Congelamiento y cálculo de hash base
    freeze_stats = adapter.freeze_base_experts(num_base_experts=2)
    assert freeze_stats["trainable_params"] > 0
    assert freeze_stats["trainable_pct"] < 50.0

    hash_before = adapter.compute_base_parameter_hash()
    assert len(hash_before) == 64

    # 6. Extirpación del experto dinámico (5 -> 4)
    success = adapter.remove_expert_all_layers(4)
    assert success is True
    assert adapter.get_num_experts(0) == 4
    assert exp.gate_up_proj.shape[0] == 4
    assert exp.down_proj.shape[0] == 4
    assert adapter.get_router(0).weight.shape[0] == 4
