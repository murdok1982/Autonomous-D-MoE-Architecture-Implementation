"""Code-free, content-addressed expert artifact storage."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, cast

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from dynamic_moe_system.adapters import MoEAdapter
from dynamic_moe_system.expert_genome.models import ArtifactReference
from dynamic_moe_system.security.paths import UnsafePathError, resolve_under_root, validate_checkpoint_path


def sha256_file(path: str | os.PathLike[str]) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_expert_state(adapter: MoEAdapter, expert_index: int) -> dict[str, torch.Tensor]:
    """Extract one expert's weights from every MoE layer.

    Supports modular ``ModuleList`` experts and packed 3-D expert tensors.
    Tensor names include the layer index, so the artifact is self-describing.
    """
    blocks = adapter.get_all_moe_blocks()
    if not blocks:
        raise ValueError("Model has no MoE blocks")
    state: dict[str, torch.Tensor] = {}
    for layer_index, (_name, block) in enumerate(blocks):
        experts = cast(Any, block.experts)
        if isinstance(experts, nn.ModuleList):
            if expert_index >= len(experts):
                raise IndexError(f"Expert {expert_index} absent from layer {layer_index}")
            for name, parameter in experts[expert_index].named_parameters():
                state[f"layer_{layer_index}.{name}"] = parameter.detach().cpu().clone().contiguous()
        elif hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
            gate_up = experts.gate_up_proj
            down = experts.down_proj
            if expert_index >= int(gate_up.shape[0]):
                raise IndexError(f"Expert {expert_index} absent from layer {layer_index}")
            state[f"layer_{layer_index}.gate_up_proj"] = gate_up[expert_index].detach().cpu().clone().contiguous()
            state[f"layer_{layer_index}.down_proj"] = down[expert_index].detach().cpu().clone().contiguous()
        else:
            raise TypeError(f"Unsupported expert container in layer {layer_index}")
    return state


class ExpertArtifactStore:
    """Stores expert tensors as safetensors plus an integrity manifest."""

    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(os.path.expanduser(root))
        os.makedirs(self.root, exist_ok=True)

    def _safe_path(self, expert_id: str, suffix: str) -> Path:
        safe_name = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in expert_id)
        return resolve_under_root(self.root, f"{safe_name}{suffix}")

    def save_expert(
        self,
        expert_id: str,
        adapter: MoEAdapter,
        expert_index: int,
        metadata: dict[str, Any] | None = None,
    ) -> ArtifactReference:
        state = extract_expert_state(adapter, expert_index)
        path = self._safe_path(expert_id, ".safetensors")
        temporary = str(path) + ".tmp"
        # safetensors refuses shared storage; clones above are contiguous.
        save_file(state, temporary, metadata={"expert_id": expert_id})
        os.replace(temporary, path)
        digest = sha256_file(path)
        size = os.path.getsize(path)
        manifest = {
            "schema_version": 1,
            "expert_id": expert_id,
            "expert_index": expert_index,
            "sha256": digest,
            "bytes": size,
            "tensors": len(state),
            "tensor_names": sorted(state),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "metadata": metadata or {},
        }
        manifest_path = self._safe_path(expert_id, ".manifest.json")
        tmp_manifest = str(manifest_path) + ".tmp"
        with open(tmp_manifest, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        os.replace(tmp_manifest, manifest_path)
        return ArtifactReference(
            path=str(path),
            sha256=digest,
            bytes=size,
            format="safetensors",
            tensors=len(state),
        )

    def verify(self, reference: ArtifactReference) -> bool:
        path = validate_checkpoint_path(reference.path, allowed_roots=[self.root], must_exist=True)
        if path.suffix != ".safetensors":
            raise UnsafePathError("Only safetensors artifacts are accepted")
        if path.stat().st_size != reference.bytes:
            return False
        return sha256_file(path) == reference.sha256

    def load(self, reference: ArtifactReference) -> dict[str, torch.Tensor]:
        if not self.verify(reference):
            raise ValueError(f"Artifact integrity verification failed: {reference.path}")
        return load_file(reference.path, device="cpu")

    def manifest_path(self, expert_id: str) -> str:
        return str(self._safe_path(expert_id, ".manifest.json"))
