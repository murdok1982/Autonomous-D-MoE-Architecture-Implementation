"""Exact parameter-integrity fingerprints.

The previous implementation converted every tensor to ``float32`` before
hashing, which silently hides bf16/fp16 bit changes and cannot certify an exact
checkpoint.  This module hashes *the original bytes*, together with parameter
name, shape and dtype.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import torch
import torch.nn as nn


def tensor_bytes(tensor: torch.Tensor) -> bytes:
    """Return exact tensor bytes without dtype conversion."""
    t = tensor.detach().cpu().contiguous()
    try:
        return t.numpy().tobytes()
    except (TypeError, RuntimeError):
        # bfloat16 and other dtypes NumPy may not understand.
        return t.view(torch.uint8).numpy().tobytes()


def tensor_digest(name: str, tensor: torch.Tensor) -> str:
    hasher = hashlib.sha256()
    hasher.update(name.encode("utf-8"))
    hasher.update(str(tuple(tensor.shape)).encode("utf-8"))
    hasher.update(str(tensor.dtype).encode("utf-8"))
    hasher.update(tensor_bytes(tensor))
    return hasher.hexdigest()


@dataclass(frozen=True)
class ParameterDigest:
    name: str
    shape: tuple[int, ...]
    dtype: str
    digest: str
    numel: int


@dataclass
class IntegritySnapshot:
    entries: dict[str, ParameterDigest] = field(default_factory=dict)
    model_digest: str = ""

    def names(self) -> list[str]:
        return sorted(self.entries)

    def to_dict(self) -> dict[str, object]:
        return {
            "model_digest": self.model_digest,
            "parameters": {
                name: {
                    "shape": list(entry.shape),
                    "dtype": entry.dtype,
                    "digest": entry.digest,
                    "numel": entry.numel,
                }
                for name, entry in sorted(self.entries.items())
            },
        }


@dataclass
class IntegrityVerification:
    ok: bool
    changed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    before_digest: str = ""
    after_digest: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "changed": list(self.changed),
            "missing": list(self.missing),
            "added": list(self.added),
            "before_digest": self.before_digest,
            "after_digest": self.after_digest,
        }


class ParameterIntegrityVerifier:
    """Capture and verify exact parameter states."""

    @staticmethod
    def _entries(
        named_tensors: Iterable[tuple[str, torch.Tensor]],
        include: Callable[[str], bool] | None = None,
    ) -> dict[str, ParameterDigest]:
        entries: dict[str, ParameterDigest] = {}
        for name, tensor in named_tensors:
            if include is not None and not include(name):
                continue
            entries[name] = ParameterDigest(
                name=name,
                shape=tuple(tensor.shape),
                dtype=str(tensor.dtype),
                digest=tensor_digest(name, tensor),
                numel=int(tensor.numel()),
            )
        return entries

    @classmethod
    def capture(
        cls,
        model: nn.Module,
        include: Callable[[str], bool] | None = None,
        extra_tensors: dict[str, torch.Tensor] | None = None,
    ) -> IntegritySnapshot:
        entries = cls._entries(model.named_parameters(), include)
        if extra_tensors:
            entries.update(cls._entries(extra_tensors.items(), include))
        ordered = [entries[name] for name in sorted(entries)]
        model_digest = hashlib.sha256(
            "".join(f"{e.name}:{e.digest};" for e in ordered).encode("utf-8")
        ).hexdigest()
        return IntegritySnapshot(entries=entries, model_digest=model_digest)

    @classmethod
    def verify(
        cls,
        model: nn.Module,
        snapshot: IntegritySnapshot,
        extra_tensors: dict[str, torch.Tensor] | None = None,
    ) -> IntegrityVerification:
        current = cls.capture(model, extra_tensors=extra_tensors)
        changed: list[str] = []
        missing: list[str] = []
        for name, before in snapshot.entries.items():
            after = current.entries.get(name)
            if after is None:
                missing.append(name)
            elif before.digest != after.digest:
                changed.append(name)
        added = sorted(set(current.entries) - set(snapshot.entries))
        ok = not changed and not missing
        return IntegrityVerification(
            ok=ok,
            changed=changed,
            missing=missing,
            added=added,
            before_digest=snapshot.model_digest,
            after_digest=current.model_digest,
        )


def hash_state_dict_exact(state_dict: dict[str, torch.Tensor]) -> str:
    """Hash a state dict exactly (names, shapes, dtypes and bytes)."""
    hasher = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name]
        hasher.update(tensor_digest(name, tensor).encode("ascii"))
    return hasher.hexdigest()
