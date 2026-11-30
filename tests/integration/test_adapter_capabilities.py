"""P7: declared adapter capabilities are test-backed."""

from __future__ import annotations

import pytest

from dynamic_moe_system.adapters import Qwen2MoeAdapter, get_moe_adapter
from dynamic_moe_system.model_integration.capabilities import (
    assert_compatible,
    get_capabilities,
    list_capabilities,
)


def test_qwen_capabilities_are_declared_and_validated():
    caps = get_capabilities("qwen2_moe")
    assert caps.validated is True
    assert "add_expert" in caps.supported_operations
    assert caps.test_evidence
    assert any("Tokenizer" in limitation or "tokenizer" in limitation for limitation in caps.limitations)
    assert_compatible("qwen2_moe", "add_expert")


def test_unsupported_operation_is_rejected():
    with pytest.raises(NotImplementedError):
        assert_compatible("qwen2_moe", "quantize_int4")


def test_unknown_architecture_is_rejected():
    with pytest.raises(KeyError):
        get_capabilities("definitely_not_a_model")


def test_architecture_detection_matches_registry():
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
    adapter = get_moe_adapter(model)
    assert isinstance(adapter, Qwen2MoeAdapter)
    assert adapter.architecture == "qwen2_moe"
    assert {caps.architecture for caps in list_capabilities()}
