"""Content-addressed checkpoint sharding and verified reassembly."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from dynamic_moe_system.persistence.integrity import tensor_digest


class ShardError(RuntimeError):
    pass


@dataclass
class ShardManifest:
    schema_version: int
    world_size: int
    tensors: dict[str, dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "world_size": self.world_size,
            "tensors": self.tensors,
        }


def save_sharded(state_dict: dict[str, torch.Tensor], directory: str, world_size: int) -> ShardManifest:
    if world_size < 1:
        raise ValueError("world_size must be >= 1")
    os.makedirs(directory, exist_ok=True)
    shards: list[dict[str, torch.Tensor]] = [{} for _ in range(world_size)]
    tensor_meta: dict[str, dict[str, Any]] = {}
    for index, name in enumerate(sorted(state_dict)):
        tensor = state_dict[name].detach().cpu().contiguous()
        shard = index % world_size
        shards[shard][name] = tensor
        tensor_meta[name] = {
            "shard": shard,
            "sha256": tensor_digest(name, tensor),
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype),
        }
    for shard_index, payload in enumerate(shards):
        path = os.path.join(directory, f"shard-{shard_index:05d}.safetensors")
        temporary = path + ".tmp"
        save_file(payload, temporary)
        os.replace(temporary, path)
    manifest = ShardManifest(schema_version=1, world_size=world_size, tensors=tensor_meta)
    manifest_path = os.path.join(directory, "shards.json")
    temporary = manifest_path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest.to_dict(), handle, indent=2, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, manifest_path)
    return manifest


def load_sharded(directory: str, verify: bool = True) -> dict[str, torch.Tensor]:
    manifest_path = os.path.join(directory, "shards.json")
    if not os.path.exists(manifest_path):
        raise ShardError(f"Missing shard manifest in {directory}")
    with open(manifest_path, encoding="utf-8") as handle:
        manifest = ShardManifest(**json.load(handle))
    merged: dict[str, torch.Tensor] = {}
    loaded_shards: dict[int, dict[str, torch.Tensor]] = {}
    for shard_index in range(manifest.world_size):
        path = os.path.join(directory, f"shard-{shard_index:05d}.safetensors")
        if not os.path.exists(path):
            raise ShardError(f"Missing shard {shard_index}: {path}")
        try:
            loaded_shards[shard_index] = load_file(path, device="cpu")
        except Exception as exc:  # noqa: BLE001 - normalize parser errors
            raise ShardError(f"Invalid shard {shard_index}: {exc}") from exc
    for name, meta in manifest.tensors.items():
        shard = int(meta["shard"])
        if name not in loaded_shards[shard]:
            raise ShardError(f"Tensor {name} missing from shard {shard}")
        tensor = loaded_shards[shard][name]
        if verify and tensor_digest(name, tensor) != meta["sha256"]:
            raise ShardError(f"Tensor digest mismatch after shard reassembly: {name}")
        merged[name] = tensor
    return merged


def list_shards(directory: str) -> list[str]:
    return sorted(
        os.path.join(directory, name)
        for name in os.listdir(directory)
        if name.startswith("shard-") and name.endswith(".safetensors")
    )
