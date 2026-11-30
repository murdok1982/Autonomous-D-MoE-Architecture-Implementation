"""D-MoE 3.0 safety primitives.

This package centralises filesystem, checkpoint, provenance, registry and
supply-chain helpers so every module uses the same hardened code path.
"""

from dynamic_moe_system.security.model_registry import (
    ApprovalRecord,
    DeploymentRecord,
    ModelRecord,
    ModelRegistry,
    ModelStatus,
    RegistryError,
)
from dynamic_moe_system.security.paths import (
    CheckpointIntegrityError,
    UnsafePathError,
    load_safetensors_file,
    redact_secrets,
    resolve_under_root,
    safe_torch_load,
    validate_checkpoint_path,
)
from dynamic_moe_system.security.provenance import (
    ArtifactFile,
    ArtifactManifest,
    ManifestError,
    VerificationResult,
    build_manifest,
    generate_keypair,
    load_manifest,
    verify_manifest,
    write_manifest,
)
from dynamic_moe_system.security.scanner import SecretFinding, dependency_inventory, generate_sbom, scan_secrets

__all__ = [
    "ApprovalRecord",
    "ArtifactFile",
    "ArtifactManifest",
    "CheckpointIntegrityError",
    "DeploymentRecord",
    "ManifestError",
    "ModelRecord",
    "ModelRegistry",
    "ModelStatus",
    "RegistryError",
    "SecretFinding",
    "UnsafePathError",
    "VerificationResult",
    "build_manifest",
    "dependency_inventory",
    "generate_keypair",
    "generate_sbom",
    "load_manifest",
    "load_safetensors_file",
    "redact_secrets",
    "resolve_under_root",
    "safe_torch_load",
    "scan_secrets",
    "validate_checkpoint_path",
    "verify_manifest",
    "write_manifest",
]
