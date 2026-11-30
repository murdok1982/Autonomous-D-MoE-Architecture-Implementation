"""P0.1: explicit synthetic vs real model loading."""

from __future__ import annotations

import pytest
import torch

from dynamic_moe_system.model_integration.loader import (
    ModelMode,
    ModelProvenanceError,
    load_model,
)
from dynamic_moe_system.test_pipeline import MockTokenizer


def _tiny_qwen(tmp_path):
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    config = Qwen2MoeConfig(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=64,
        num_experts=2,
        num_experts_per_tok=1,
        vocab_size=128,
    )
    model = Qwen2MoeForCausalLM(config)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.01)
    model.save_pretrained(tmp_path, safe_serialization=True)
    return model


def test_real_mode_loads_checkpoint_and_records_provenance(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    original = _tiny_qwen(str(checkpoint))
    tokenizer = MockTokenizer(vocab_size=128)

    loaded = load_model(
        ModelMode.REAL,
        model_id_or_path=str(checkpoint),
        tokenizer=tokenizer,
        allowed_roots=[str(tmp_path)],
    )

    assert loaded.provenance.mode == ModelMode.REAL.value
    assert loaded.provenance.is_pretrained is True
    assert loaded.provenance.weights_loaded_from_checkpoint is True
    assert loaded.provenance.resolved_path == str(checkpoint.resolve())
    assert len(loaded.provenance.weight_fingerprint) == 64
    assert loaded.provenance.num_parameters > 0
    assert "Tokenizer was supplied by the caller" in " ".join(loaded.provenance.limitations)

    original_state = original.state_dict()
    loaded_state = loaded.model.state_dict()
    for name, tensor in original_state.items():
        assert torch.equal(tensor.cpu(), loaded_state[name].cpu()), f"weight mismatch for {name}"


def test_real_mode_requires_checkpoint():
    with pytest.raises(ModelProvenanceError):
        load_model(ModelMode.REAL)
    with pytest.raises(FileNotFoundError):
        load_model(
            ModelMode.REAL,
            model_id_or_path="/tmp/definitely-not-a-dmoe-checkpoint",
            allowed_roots=["/tmp"],
        )


def test_real_mode_rejects_fingerprint_mismatch(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    _tiny_qwen(str(checkpoint))
    with pytest.raises(ModelProvenanceError, match="fingerprint mismatch"):
        load_model(
            ModelMode.REAL,
            model_id_or_path=str(checkpoint),
            tokenizer=MockTokenizer(vocab_size=128),
            expected_fingerprint="0" * 64,
            allowed_roots=[str(tmp_path)],
        )


def test_synthetic_mode_is_never_marked_pretrained():
    from dynamic_moe_system.test_pipeline import MockMoEModel

    loaded = load_model(
        ModelMode.SYNTHETIC,
        synthetic_factory=lambda: MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2),
        tokenizer=MockTokenizer(vocab_size=128),
    )
    assert loaded.provenance.is_pretrained is False
    assert loaded.provenance.weights_loaded_from_checkpoint is False
    assert loaded.provenance.mode == ModelMode.SYNTHETIC.value
