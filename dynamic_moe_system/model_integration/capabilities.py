"""Explicit model-capability registry.

Compatibility is a claim that must be backed by test evidence.  Adapters declare
what they support, what they do not, and which tests prove it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ModelCapabilities:
    architecture: str
    transformers_range: str
    modifiable_components: list[str]
    expert_insertion: str
    supported_operations: list[str]
    limitations: list[str]
    test_evidence: list[str] = field(default_factory=list)
    validated: bool = False

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_REGISTRY: dict[str, ModelCapabilities] = {
    "qwen2_moe": ModelCapabilities(
        architecture="Qwen2-MoE (Qwen2MoeForCausalLM)",
        transformers_range=">=4.44,<6",
        modifiable_components=["gate (router)", "experts.gate_up_proj", "experts.down_proj", "config.num_experts"],
        expert_insertion="Concatenate new slices on the expert axis of packed 3D tensors and append a router row.",
        supported_operations=["add_expert", "remove_expert", "freeze_base", "save_pretrained", "load_pretrained"],
        limitations=[
            "Only local checkpoints are loaded by default; trust_remote_code is disabled.",
            "Slicing packed tensors may trigger torch.compile recompilation.",
            "Tokenizer must be supplied by the checkpoint or explicitly by the caller.",
        ],
        test_evidence=[
            "tests/integration/test_real_moe_adapter.py",
            "tests/integration/test_adapter_capabilities.py",
        ],
        validated=True,
    ),
    "mixtral": ModelCapabilities(
        architecture="Mixtral (MixtralForCausalLM)",
        transformers_range=">=4.44,<6",
        modifiable_components=["gate (router)", "experts.gate_up_proj", "experts.down_proj", "config.num_local_experts"],
        expert_insertion="Concatenate new slices on the expert axis of packed 3D tensors and append a router row.",
        supported_operations=["add_expert", "remove_expert", "freeze_base", "save_pretrained", "load_pretrained"],
        limitations=[
            "Only validated with small local configurations in CI (no multi-billion parameter checkpoint).",
            "Packed tensor slicing is not compile-stable.",
        ],
        test_evidence=["tests/integration/test_adapter_capabilities.py"],
        validated=True,
    ),
    "synthetic_modular": ModelCapabilities(
        architecture="Synthetic modular MoE (ModuleList experts)",
        transformers_range="N/A",
        modifiable_components=["experts ModuleList", "gate Linear"],
        expert_insertion="Deep-copy an expert, reinitialise scaled Kaiming weights, append router row.",
        supported_operations=["add_expert", "remove_expert", "freeze_base", "save_safetensors"],
        limitations=["Synthetic architecture; results do not transfer to production LLMs."],
        test_evidence=["test_pipeline.py", "tests/unit/test_tensor_surgery.py"],
        validated=True,
    ),
}


def get_capabilities(architecture: str) -> ModelCapabilities:
    key = architecture.lower()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown architecture capability record: {architecture}")
    return _REGISTRY[key]


def list_capabilities() -> list[ModelCapabilities]:
    return list(_REGISTRY.values())


def assert_compatible(architecture: str, operation: str) -> None:
    caps = get_capabilities(architecture)
    if not caps.validated:
        raise RuntimeError(f"Architecture {architecture} is not test-validated.")
    if operation not in caps.supported_operations:
        raise NotImplementedError(
            f"Operation {operation!r} is not supported for {architecture}. Supported: {caps.supported_operations}"
        )
