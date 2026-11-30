"""Filesystem and deserialisation hardening for checkpoints and datasets.

Threat model:
- A caller-controlled relative path must never escape an explicit root.
- Checkpoints coming from outside the local trust boundary must not execute
  pickle code.  ``torch.load`` is therefore only used with ``weights_only=True``
  and safetensors is preferred for weight tensors.
- Secrets must never be written to telemetry logs.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch


class UnsafePathError(ValueError):
    """Raised when a path escapes its allowed root or contains traversal."""


class CheckpointIntegrityError(ValueError):
    """Raised when a checkpoint cannot be read with a safe loader."""


_SAFE_SUFFIXES = {
    ".safetensors",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".txt",
    ".md",
    ".pt",
    ".bin",
}

_SECRET_PATTERNS = (
    re.compile(r"(sk-[A-Za-z0-9_\-]{8,})"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)([^\s,;]+)"),
    re.compile(r"(?i)(authorization:\s*bearer\s+)([^\s]+)"),
)


def resolve_under_root(root: str | os.PathLike[str], untrusted: str | os.PathLike[str]) -> Path:
    """Resolve ``untrusted`` beneath ``root`` and reject escapes.

    Absolute inputs are accepted only when they already live inside ``root``.
    Raw ``..`` components are rejected even if the resolved path happens to
    remain inside the root: fail closed and keep semantics obvious.
    """
    root_path = Path(root).expanduser().resolve()
    raw = Path(untrusted).expanduser()
    if any(part == ".." for part in raw.parts):
        raise UnsafePathError(f"Path traversal component rejected: {untrusted!r}")
    candidate = raw if raw.is_absolute() else root_path / raw
    candidate = candidate.resolve()
    try:
        candidate.relative_to(root_path)
    except ValueError as exc:
        raise UnsafePathError(f"Path escapes allowed root {root_path}: {candidate}") from exc
    return candidate


def validate_checkpoint_path(
    path: str | os.PathLike[str],
    allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
    must_exist: bool = True,
) -> Path:
    """Validate a checkpoint path before it is touched by a loader.

    Directories are accepted (Hugging Face checkpoints); files must have an
    allow-listed suffix.  ``allowed_roots`` is mandatory in spirit for any
    request that originates outside the process trust boundary.
    """
    candidate = Path(path).expanduser()
    if any(part == ".." for part in candidate.parts):
        raise UnsafePathError(f"Path traversal component rejected: {path!r}")

    resolved = candidate.resolve()
    if allowed_roots is not None:
        roots = [Path(r).expanduser().resolve() for r in allowed_roots]
        if not any(_is_relative_to(resolved, r) for r in roots):
            raise UnsafePathError(f"Checkpoint path {resolved} is outside allowed roots {roots}")

    if must_exist and not resolved.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {resolved}")

    if resolved.is_file() and resolved.suffix.lower() not in _SAFE_SUFFIXES:
        raise UnsafePathError(f"Disallowed checkpoint suffix: {resolved.suffix!r}")
    return resolved


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def load_safetensors_file(path: str | os.PathLike[str]) -> dict[str, torch.Tensor]:
    """Load tensors with safetensors (no code execution)."""
    from safetensors.torch import load_file

    resolved = validate_checkpoint_path(path)
    if resolved.suffix.lower() != ".safetensors":
        raise CheckpointIntegrityError(f"Expected a .safetensors file, got {resolved}")
    try:
        return load_file(str(resolved), device="cpu")
    except Exception as exc:  # noqa: BLE001 - wrap parser errors
        raise CheckpointIntegrityError(f"Invalid safetensors checkpoint {resolved}: {exc}") from exc


def safe_torch_load(path: str | os.PathLike[str], map_location: Any = "cpu") -> Any:
    """Load a torch artefact without permitting arbitrary pickle execution."""
    resolved = validate_checkpoint_path(path)
    try:
        return torch.load(str(resolved), map_location=map_location, weights_only=True)
    except TypeError:  # pragma: no cover - very old torch
        raise CheckpointIntegrityError(
            "This PyTorch version cannot load with weights_only=True; refusing unsafe deserialisation."
        ) from None
    except Exception as exc:  # noqa: BLE001 - wrap parser errors
        raise CheckpointIntegrityError(f"Unsafe or corrupt torch checkpoint {resolved}: {exc}") from exc


def redact_secrets(text: str) -> str:
    """Redact common credential shapes from logs and error messages."""
    redacted = text
    for pattern in _SECRET_PATTERNS:
        redacted = pattern.sub(lambda m: m.group(1) + "***REDACTED***" if m.lastindex and m.lastindex >= 2 else "***REDACTED***", redacted)
    return redacted


def redact_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively redact strings in a telemetry payload."""
    out: dict[str, Any] = {}
    for key, value in payload.items():
        if isinstance(value, str):
            out[key] = redact_secrets(value)
        elif isinstance(value, Mapping):
            out[key] = redact_mapping(value)
        elif isinstance(value, list):
            out[key] = [
                redact_secrets(v)
                if isinstance(v, str)
                else redact_mapping(v)
                if isinstance(v, Mapping)
                else [redact_secrets(x) if isinstance(x, str) else x for x in v]
                if isinstance(v, list)
                else v
                for v in value
            ]
        else:
            out[key] = value
    return out
