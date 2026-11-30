"""D-MoE 2.0 safety primitives.

This package centralises filesystem, checkpoint and secret-handling helpers so
that every module uses the same hardened code path.
"""

from dynamic_moe_system.security.paths import (
    CheckpointIntegrityError,
    UnsafePathError,
    load_safetensors_file,
    redact_secrets,
    resolve_under_root,
    safe_torch_load,
    validate_checkpoint_path,
)

__all__ = [
    "CheckpointIntegrityError",
    "UnsafePathError",
    "load_safetensors_file",
    "redact_secrets",
    "resolve_under_root",
    "safe_torch_load",
    "validate_checkpoint_path",
]
