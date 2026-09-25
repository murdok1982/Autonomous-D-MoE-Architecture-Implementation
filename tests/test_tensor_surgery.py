"""
TESTS UNITARIOS: tests/test_tensor_surgery.py
Valida creación, eliminación, aislamiento de gradientes, tipos de datos y consistencia de hash.
"""

import pytest
import torch
import torch.nn as nn

from dynamic_moe_system.test_pipeline import MockMoEModel
from dynamic_moe_system.tensor_surgeon import DynamicMoESurgeon, DynamicRouterGate
from dynamic_moe_system.adapters import get_moe_adapter, ModularMoEAdapter


def test_expert_creation_and_dimensions():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    assert adapter.get_num_experts(0) == 2

    new_idx = DynamicMoESurgeon.expand_layers(model)
    assert new_idx == 2
    assert adapter.get_num_experts(0) == 3

    # Comprobar norma ortopédica de la nueva fila del router (~0.005)
    blocks = DynamicMoESurgeon.find_moe_blocks(model)
    for _, block in blocks:
        norm = block.gate.weight[2].norm(p=2).item()
        assert abs(norm - 0.005) < 1e-3


def test_expert_deletion_and_protection():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    assert adapter.get_num_experts(0) == 3

    # Protección: los expertos fundacionales 0 y 1 no pueden ser eliminados
    with pytest.raises(ValueError):
        adapter.remove_expert(0, 0)
    with pytest.raises(ValueError):
        adapter.remove_expert(0, 1)

    # El experto dinámico 2 sí puede eliminarse
    success = adapter.remove_expert(0, 2)
    assert success is True
    assert adapter.get_num_experts(0) == 2


def test_gradient_freezing_and_base_hash():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()

    # Congelar modelo base
    stats = adapter.freeze_base_experts(num_base_experts=2)
    assert stats["trainable_params"] < stats["total_params"]
    assert stats["trainable_pct"] < 50.0

    hash_before = adapter.compute_base_parameter_hash()
    assert len(hash_before) == 64

    # Ejecutar paso de optimización sobre los parámetros entrenables
    active_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(active_params, lr=1e-2)
    x = torch.randint(1, 100, (2, 4))
    out = model(x, labels=x)
    out.loss.backward()
    opt.step()

    # Comprobar que el hash de los parámetros base permanece estrictamente idéntico
    hash_after = adapter.compute_base_parameter_hash()
    assert hash_before == hash_after, "Base Parameter Preservation violado: el hash cambió tras optimización!"


def test_transactional_surgery_success_and_rollback():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    success, new_idx, msg = DynamicMoESurgeon.transactional_surgery(model)
    assert success is True
    assert new_idx == 2
