"""Explicit synthetic vs. real-model loading with recorded provenance.

A model is only labelled ``real_model`` when weights come from a verified local
checkpoint.  Randomly initialised architectures are always ``synthetic``.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.nn as nn

from dynamic_moe_system.adapters import MoEAdapter, get_moe_adapter
from dynamic_moe_system.persistence.integrity import hash_state_dict_exact
from dynamic_moe_system.security.paths import UnsafePathError, validate_checkpoint_path


class ModelMode(str, Enum):
    SYNTHETIC = "synthetic_mode"
    REAL = "real_model_mode"


class ModelProvenanceError(RuntimeError):
    """Raised when the requested mode cannot be supported honestly."""


def resolve_model_mode(value: str | ModelMode) -> ModelMode:
    """Accept short CLI aliases while storing explicit mode names."""
    if isinstance(value, ModelMode):
        return value
    aliases = {
        "synthetic": ModelMode.SYNTHETIC,
        "synthetic_mode": ModelMode.SYNTHETIC,
        "real": ModelMode.REAL,
        "real_model": ModelMode.REAL,
        "real_model_mode": ModelMode.REAL,
    }
    try:
        return aliases[str(value).lower()]
    except KeyError as exc:
        raise ModelProvenanceError(f"Unknown model mode: {value!r}") from exc


@dataclass
class ModelProvenance:
    mode: str
    model_id: str
    architecture: str
    is_pretrained: bool
    weights_loaded_from_checkpoint: bool
    resolved_path: str | None
    weight_fingerprint: str
    config_hash: str
    num_parameters: int
    tokenizer_source: str
    loaded_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    verification_method: str = "sha256_exact_state_dict"
    limitations: list = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)


@dataclass
class LoadedModel:
    model: nn.Module
    tokenizer: Any
    provenance: ModelProvenance
    adapter: MoEAdapter


def _config_hash(config: Any) -> str:
    if config is None:
        return hashlib.sha256(b"no-config").hexdigest()
    payload: Any
    if hasattr(config, "to_dict"):
        payload = config.to_dict()
    elif hasattr(config, "__dict__"):
        payload = {k: v for k, v in config.__dict__.items() if not k.startswith("_")}
    else:
        payload = str(config)
    return hashlib.sha256(json.dumps(payload, default=str, sort_keys=True).encode("utf-8")).hexdigest()


def _weight_fingerprint(model: nn.Module) -> str:
    state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
    return hash_state_dict_exact(state)


def _validate_weights(model: nn.Module, expected_fingerprint: str | None = None) -> str:
    parameters = list(model.parameters())
    if not parameters:
        raise ModelProvenanceError("Loaded model has no parameters.")
    for parameter in parameters:
        if not torch.isfinite(parameter).all():
            raise ModelProvenanceError("Loaded checkpoint contains NaN/Inf parameters.")
    if all(float(parameter.detach().abs().sum()) == 0.0 for parameter in parameters):
        raise ModelProvenanceError("Loaded checkpoint weights are all zero; refusing to label it real.")
    fingerprint = _weight_fingerprint(model)
    if expected_fingerprint is not None and fingerprint != expected_fingerprint:
        raise ModelProvenanceError(
            f"Checkpoint fingerprint mismatch: expected {expected_fingerprint}, got {fingerprint}."
        )
    return fingerprint


def load_model(
    mode: str | ModelMode,
    model_id_or_path: str | None = None,
    tokenizer: Any | None = None,
    synthetic_factory: Callable[[], nn.Module] | None = None,
    expected_fingerprint: str | None = None,
    allowed_roots: list | None = None,
    **model_kwargs: Any,
) -> LoadedModel:
    """Load a model under an explicit, honest mode."""
    resolved_mode = resolve_model_mode(mode)

    if resolved_mode is ModelMode.SYNTHETIC:
        if synthetic_factory is not None:
            model = synthetic_factory()
        else:
            from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer

            model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
            tokenizer = tokenizer or MockTokenizer(vocab_size=128)
        fingerprint = _weight_fingerprint(model)
        provenance = ModelProvenance(
            mode=resolved_mode.value,
            model_id=model_id_or_path or f"synthetic://{model.__class__.__name__}",
            architecture=model.__class__.__name__,
            is_pretrained=False,
            weights_loaded_from_checkpoint=False,
            resolved_path=None,
            weight_fingerprint=fingerprint,
            config_hash=_config_hash(getattr(model, "config", None)),
            num_parameters=sum(p.numel() for p in model.parameters()),
            tokenizer_source=type(tokenizer).__name__ if tokenizer is not None else "none",
            verification_method="random_initialisation_fingerprint",
            limitations=["Weights are randomly initialised; no scientific claim of language ability is valid."],
        )
        return LoadedModel(model=model, tokenizer=tokenizer, provenance=provenance, adapter=get_moe_adapter(model))

    # Real model mode -----------------------------------------------------
    if not model_id_or_path:
        raise ModelProvenanceError(
            "real_model_mode requires a local checkpoint path. "
            "Randomly initialised architectures must use synthetic_mode."
        )
    env_roots = os.getenv("DMOE_CHECKPOINT_ROOT")
    if allowed_roots is None and env_roots:
        allowed_roots = [item for item in env_roots.split(os.pathsep) if item]
    if allowed_roots is None:
        raise UnsafePathError(
            "real_model_mode requires allowed_roots or DMOE_CHECKPOINT_ROOT; "
            "refusing unconfined checkpoint paths."
        )
    checkpoint = validate_checkpoint_path(model_id_or_path, allowed_roots=allowed_roots, must_exist=True)
    if not checkpoint.is_dir():
        raise ModelProvenanceError(
            f"real_model_mode expects a Hugging Face checkpoint directory, got {checkpoint}."
        )
    config_path = checkpoint / "config.json"
    if not config_path.exists():
        raise ModelProvenanceError(f"No config.json found in checkpoint directory {checkpoint}.")

    from transformers import AutoModelForCausalLM

    kwargs = dict(model_kwargs)
    kwargs.setdefault("local_files_only", True)
    kwargs.setdefault("trust_remote_code", False)
    model = AutoModelForCausalLM.from_pretrained(str(checkpoint), **kwargs)
    fingerprint = _validate_weights(model, expected_fingerprint=expected_fingerprint)

    tokenizer_source = "provided"
    limitations: list[str] = []
    if tokenizer is None:
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                str(checkpoint), local_files_only=True, trust_remote_code=False
            )
            tokenizer_source = "checkpoint"
        except Exception:
            tokenizer_source = "missing"
            limitations.append(
                "No compatible tokenizer was available in the checkpoint; real-model text evaluation is blocked."
            )
    else:
        limitations.append("Tokenizer was supplied by the caller and is not verified against the checkpoint vocabulary.")

    provenance = ModelProvenance(
        mode=resolved_mode.value,
        model_id=model_id_or_path,
        architecture=model.__class__.__name__,
        is_pretrained=True,
        weights_loaded_from_checkpoint=True,
        resolved_path=str(checkpoint),
        weight_fingerprint=fingerprint,
        config_hash=_config_hash(getattr(model, "config", None)),
        num_parameters=sum(p.numel() for p in model.parameters()),
        tokenizer_source=tokenizer_source,
        limitations=limitations,
    )
    return LoadedModel(model=model, tokenizer=tokenizer, provenance=provenance, adapter=get_moe_adapter(model))


def save_custom_checkpoint(model: nn.Module, path: str, metadata: dict[str, Any] | None = None) -> str:
    """Save a non-Hugging Face model with safetensors plus metadata."""
    from safetensors.torch import save_file

    os.makedirs(path, exist_ok=True)
    state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    weights_path = os.path.join(path, "model.safetensors")
    save_file(state, weights_path)
    manifest = {
        "architecture": model.__class__.__name__,
        "format": "safetensors",
        "weight_fingerprint": hash_state_dict_exact(state),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "metadata": metadata or {},
    }
    with open(os.path.join(path, "checkpoint.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    return weights_path
