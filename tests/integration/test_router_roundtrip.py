"""P0.10: lossless DynamicRouterGate persistence."""

from __future__ import annotations

import os

import torch

from dynamic_moe_system.adapters import get_moe_adapter, load_pretrained_moe_model
from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer


def test_dynamic_router_state_dict_roundtrip_modular(tmp_path):
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    adapter = get_moe_adapter(model)
    adapter.add_expert_all_layers()
    adapter.add_expert_all_layers()
    saved_metadata = adapter.save_model(str(tmp_path))
    assert saved_metadata["moe_blocks"]["layers.0.moe_block"]["router_class"] == "DynamicRouterGate"

    restored = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    restored_adapter = get_moe_adapter(restored)
    restored_adapter.add_expert_all_layers()
    restored_adapter.add_expert_all_layers()

    from safetensors.torch import load_file

    state = load_file(os.path.join(tmp_path, "model.safetensors"))
    restored.load_state_dict(state, strict=True)

    original = model.state_dict()
    loaded = restored.state_dict()
    for name, tensor in original.items():
        assert torch.equal(tensor, loaded[name]), f"mismatch in {name}"

    model.eval()
    restored.eval()
    input_ids = torch.tensor([[1, 4, 7, 9, 2]])
    with torch.no_grad():
        out_a = model(input_ids).logits
        out_b = restored(input_ids).logits
    assert torch.allclose(out_a, out_b, atol=1e-6)


def test_qwen_save_pretrained_restores_dynamic_gate(tmp_path):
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
    adapter.add_expert_all_layers()
    checkpoint = tmp_path / "qwen"
    adapter.save_model(str(checkpoint))

    loaded_model, loaded_adapter, metadata, _tokenizer = load_pretrained_moe_model(
        str(checkpoint),
        tokenizer=MockTokenizer(vocab_size=128),
        allowed_roots=[str(tmp_path)],
    )

    original_router = adapter.get_router(0)
    loaded_router = loaded_adapter.get_router(0)
    # Fused architectures keep their native router class; the expanded rows are
    # restored through config.num_experts + the saved weight tensor.
    assert type(loaded_router).__name__ == type(original_router).__name__
    assert loaded_adapter.get_num_experts(0) == 3
    assert torch.equal(loaded_router.weight.detach(), original_router.weight.detach())
    assert metadata["moe_blocks"]

    model.eval()
    loaded_model.eval()
    input_ids = torch.tensor([[2, 5, 8, 11]])
    with torch.no_grad():
        out_a = model(input_ids).logits
        out_b = loaded_model(input_ids).logits
    assert torch.allclose(out_a, out_b, atol=1e-5)
