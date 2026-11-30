"""P0.12: exact parameter-integrity fingerprints."""

from __future__ import annotations

import torch

from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.persistence.integrity import ParameterIntegrityVerifier, tensor_digest
from dynamic_moe_system.test_pipeline import MockMoEModel


def test_one_bit_change_is_detected():
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    adapter.freeze_base_experts()

    snapshot = adapter.capture_base_integrity()
    before = adapter.compute_base_parameter_hash()
    with torch.no_grad():
        model.embed.weight.data[0, 0] += torch.tensor(1e-6)
    after = adapter.compute_base_parameter_hash()
    verification = adapter.verify_base_integrity(snapshot)

    assert before != after
    assert verification.ok is False
    assert "embed.weight" in verification.changed


def test_fingerprint_includes_name_shape_and_dtype():
    tensor = torch.arange(8, dtype=torch.float32)
    a = tensor_digest("layer.weight", tensor)
    b = tensor_digest("layer.other", tensor)
    c = tensor_digest("layer.weight", tensor.reshape(2, 4))
    d = tensor_digest("layer.weight", tensor.to(torch.bfloat16))
    assert len({a, b, c, d}) == 4


def test_bfloat16_bit_flip_is_detected():
    tensor = torch.ones(4, 4, dtype=torch.bfloat16)
    before = tensor_digest("p", tensor)
    raw = tensor.view(torch.int16)
    raw[0, 0] += 1
    after = tensor_digest("p", tensor)
    assert before != after


def test_requires_grad_alone_is_not_enough():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(2, 2))

    model = Tiny()
    snapshot = ParameterIntegrityVerifier.capture(model)
    with torch.no_grad():
        model.weight.data[0, 0] = 2.0
    verification = ParameterIntegrityVerifier.verify(model, snapshot)
    assert verification.ok is False
    assert verification.changed == ["weight"]
