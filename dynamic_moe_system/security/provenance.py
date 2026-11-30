"""Artifact integrity manifests and optional Ed25519 signatures.

A SHA-256 digest detects corruption but does not prove who produced an
artifact.  Signatures are therefore optional and explicit: an unsigned manifest
is reported as ``signature_status="unsigned"``, never as authentic.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from dynamic_moe_system.security.paths import resolve_under_root


class ManifestError(ValueError):
    pass


class ArtifactFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)


class ArtifactManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: int = 1
    manifest_id: str
    created_at: str
    model_id: str
    revision: str | None = None
    files: list[ArtifactFile]
    metadata: dict[str, Any] = Field(default_factory=dict)
    manifest_hash: str = ""
    signature_algorithm: str = "none"
    signer: str | None = None
    signature: str | None = None

    def canonical(self) -> str:
        payload = self.model_dump(mode="json")
        payload.pop("signature", None)
        payload.pop("manifest_hash", None)
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def compute_hash(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass
class VerificationResult:
    ok: bool
    manifest_hash_ok: bool
    files_ok: bool
    signature_status: str
    integrity_ok: bool = False
    authentic: bool = False
    errors: list[str] = field(default_factory=list)
    verified_files: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "manifest_hash_ok": self.manifest_hash_ok,
            "files_ok": self.files_ok,
            "signature_status": self.signature_status,
            "integrity_ok": self.integrity_ok,
            "authentic": self.authentic,
            "errors": list(self.errors),
            "verified_files": self.verified_files,
        }


def sha256_file(path: str | os.PathLike[str]) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def build_manifest(
    root: str,
    files: list[str],
    model_id: str,
    revision: str | None = None,
    metadata: dict[str, Any] | None = None,
    signer: str | None = None,
    private_key_b64: str | None = None,
) -> ArtifactManifest:
    root_path = os.path.abspath(root)
    entries: list[ArtifactFile] = []
    for relative in files:
        resolved = resolve_under_root(root_path, relative)
        if not resolved.is_file():
            raise FileNotFoundError(f"Manifest artifact missing: {relative}")
        entries.append(
            ArtifactFile(
                path=str(resolved.relative_to(root_path)).replace(os.sep, "/"),
                sha256=sha256_file(resolved),
                bytes=resolved.stat().st_size,
            )
        )
    manifest = ArtifactManifest(
        manifest_id=hashlib.sha256(f"{model_id}:{time.time_ns()}".encode()).hexdigest()[:24],
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        model_id=model_id,
        revision=revision,
        files=entries,
        metadata=metadata or {},
        signature_algorithm="ed25519" if private_key_b64 else "none",
        signer=signer if private_key_b64 else None,
    )
    manifest.manifest_hash = manifest.compute_hash()
    if private_key_b64:
        manifest.signature = sign_manifest(manifest, private_key_b64)
    return manifest


def write_manifest(manifest: ArtifactManifest, root: str) -> str:
    path = resolve_under_root(root, "manifest.json")
    temporary = str(path) + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(manifest.to_dict(), handle, indent=2, sort_keys=True)
    os.replace(temporary, path)
    return str(path)


def load_manifest(root: str) -> ArtifactManifest:
    path = resolve_under_root(root, "manifest.json")
    with open(path, encoding="utf-8") as handle:
        return ArtifactManifest.model_validate(json.load(handle))


def verify_manifest(
    root: str,
    public_key_b64: str | None = None,
    allow_unsigned: bool = False,
) -> VerificationResult:
    """Verify integrity and (optionally) authenticity.

    ``integrity_ok`` means files and manifest hashes match.
    ``authentic`` means an Ed25519 signature verified under the supplied key.
    ``ok`` is the policy decision: it requires integrity, a valid signature, or
    an explicit ``allow_unsigned=True`` policy.  An unsigned artifact is never
    reported as authentic.
    """
    root_path = os.path.abspath(root)
    try:
        manifest = load_manifest(root_path)
    except Exception as exc:  # noqa: BLE001
        return VerificationResult(
            False, False, False, "missing",
            integrity_ok=False, authentic=False, errors=[f"manifest unreadable: {exc}"]
        )
    errors: list[str] = []
    manifest_hash_ok = manifest.manifest_hash == manifest.compute_hash()
    if not manifest_hash_ok:
        errors.append("manifest hash mismatch")
    verified = 0
    file_errors: list[str] = []
    for entry in manifest.files:
        try:
            path = resolve_under_root(root_path, entry.path)
        except Exception as exc:  # noqa: BLE001
            file_errors.append(f"unsafe path {entry.path!r}: {exc}")
            continue
        if not path.is_file():
            file_errors.append(f"missing file {entry.path}")
            continue
        if path.stat().st_size != entry.bytes:
            file_errors.append(f"size mismatch {entry.path}")
            continue
        if sha256_file(path) != entry.sha256:
            file_errors.append(f"hash mismatch {entry.path}")
            continue
        verified += 1
    files_ok = verified == len(manifest.files) and not file_errors
    errors.extend(file_errors)
    integrity_ok = manifest_hash_ok and files_ok
    if manifest.signature_algorithm == "none" or not manifest.signature:
        signature_status = "unsigned"
    elif public_key_b64 is None:
        signature_status = "unverified_no_public_key"
    else:
        try:
            signature_status = "valid" if verify_signature(manifest, public_key_b64) else "invalid"
            if signature_status == "invalid":
                errors.append("signature invalid")
        except Exception as exc:  # noqa: BLE001
            signature_status = "invalid"
            errors.append(f"signature verification failed: {exc}")
    authentic = signature_status == "valid"
    policy_ok = authentic or (signature_status == "unsigned" and allow_unsigned)
    return VerificationResult(
        ok=integrity_ok and policy_ok,
        manifest_hash_ok=manifest_hash_ok,
        files_ok=files_ok,
        signature_status=signature_status,
        integrity_ok=integrity_ok,
        authentic=authentic,
        errors=errors,
        verified_files=verified,
    )


# Ed25519 is optional; absence is explicit, never silently treated as valid.
def _ed25519():
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ManifestError(
            "Ed25519 signatures require the optional 'security' extra: pip install -e '.[security]'"
        ) from exc
    return Ed25519PrivateKey, Ed25519PublicKey


def generate_keypair() -> tuple[str, str]:
    private_cls, _ = _ed25519()
    private = private_cls.generate()
    from cryptography.hazmat.primitives import serialization

    private_bytes = private.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    )
    public_bytes = private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return base64.b64encode(private_bytes).decode(), base64.b64encode(public_bytes).decode()


def sign_manifest(manifest: ArtifactManifest, private_key_b64: str) -> str:
    private_cls, _ = _ed25519()
    key = private_cls.from_private_bytes(base64.b64decode(private_key_b64))
    return base64.b64encode(key.sign(manifest.canonical().encode("utf-8"))).decode()


def verify_signature(manifest: ArtifactManifest, public_key_b64: str) -> bool:
    _, public_cls = _ed25519()
    if not manifest.signature:
        return False
    key = public_cls.from_public_bytes(base64.b64decode(public_key_b64))
    try:
        key.verify(base64.b64decode(manifest.signature), manifest.canonical().encode("utf-8"))
        return True
    except Exception:  # noqa: BLE001
        return False
