"""Artifact manifests, signatures, model registry approvals and rollback."""

from __future__ import annotations

import pytest

from dynamic_moe_system.security.model_registry import ModelRegistry, ModelStatus, RegistryError
from dynamic_moe_system.security.provenance import (
    build_manifest,
    verify_manifest,
    write_manifest,
)


def _artifact(tmp_path):
    artifact_dir = tmp_path / "model"
    artifact_dir.mkdir()
    (artifact_dir / "config.json").write_text('{"model": "tiny"}', encoding="utf-8")
    (artifact_dir / "weights.safetensors").write_bytes(b"fake-weights")
    manifest = build_manifest(
        str(artifact_dir),
        ["config.json", "weights.safetensors"],
        model_id="tiny-moe",
        revision="r1",
        metadata={"dataset": "synthetic-v1"},
    )
    write_manifest(manifest, str(artifact_dir))
    return artifact_dir, manifest


def test_manifest_detects_tampering(tmp_path):
    artifact_dir, _manifest = _artifact(tmp_path)
    unsigned = verify_manifest(str(artifact_dir))
    assert unsigned.integrity_ok is True
    assert unsigned.ok is False  # unsigned is integrity-only, not authentic
    assert unsigned.signature_status == "unsigned"
    with open(artifact_dir / "weights.safetensors", "ab") as handle:
        handle.write(b"tamper")
    result = verify_manifest(str(artifact_dir))
    assert not result.integrity_ok
    assert any("size mismatch" in error or "hash mismatch" in error for error in result.errors)


def test_manifest_signature_is_optional_and_explicit(tmp_path):
    pytest.importorskip("cryptography")
    from dynamic_moe_system.security.provenance import generate_keypair, verify_signature

    artifact_dir = tmp_path / "signed"
    artifact_dir.mkdir()
    (artifact_dir / "w.bin").write_bytes(b"data")
    private_key, public_key = generate_keypair()
    manifest = build_manifest(
        str(artifact_dir),
        ["w.bin"],
        model_id="signed",
        signer="ci",
        private_key_b64=private_key,
    )
    write_manifest(manifest, str(artifact_dir))
    result = verify_manifest(str(artifact_dir), public_key_b64=public_key)
    assert result.ok
    assert result.signature_status == "valid"
    assert verify_signature(manifest, public_key)
    unsigned = build_manifest(str(artifact_dir), ["w.bin"], model_id="unsigned")
    assert unsigned.signature_algorithm == "none"
    assert unsigned.signature is None


def test_registry_requires_manifest_and_tests_before_promotion(tmp_path):
    artifact_dir, manifest = _artifact(tmp_path)
    registry = ModelRegistry(str(tmp_path / "registry.json"), allow_unsigned=True)
    registry.register(
        "tiny-moe",
        "v1",
        str(artifact_dir),
        fingerprint="a" * 64,
        manifest_hash=manifest.manifest_hash,
    )
    with pytest.raises(RegistryError):
        registry.promote("tiny-moe", "v1")
    approved = registry.approve(
        "tiny-moe",
        "v1",
        approver="qa",
        evidence={"unit_tests": True, "integration_tests": True, "security_critical": 0, "security_high": 0},
    )
    assert approved.status is ModelStatus.APPROVED
    active = registry.promote("tiny-moe", "v1", reason="release")
    assert active.status is ModelStatus.ACTIVE
    assert active.deployment_history[-1].action == "promoted"


def test_registry_rejects_approval_with_security_findings(tmp_path):
    artifact_dir, _manifest = _artifact(tmp_path)
    registry = ModelRegistry(str(tmp_path / "registry.json"), allow_unsigned=True)
    registry.register("m", "v1", str(artifact_dir), fingerprint="b" * 64)
    record = registry.approve(
        "m",
        "v1",
        approver="qa",
        evidence={"unit_tests": True, "integration_tests": True, "security_high": 1},
    )
    assert record.status is ModelStatus.REJECTED


def test_unsigned_manifest_is_not_promotable_by_default(tmp_path):
    artifact_dir, _manifest = _artifact(tmp_path)
    registry = ModelRegistry(str(tmp_path / "registry.json"))
    registry.register("m", "v1", str(artifact_dir), fingerprint="c" * 64)
    record = registry.approve(
        "m",
        "v1",
        approver="qa",
        evidence={"unit_tests": True, "integration_tests": True, "security_critical": 0, "security_high": 0},
    )
    assert record.status is ModelStatus.CANDIDATE
    assert record.manifest_verified is True
    assert record.signature_verified is False
    with pytest.raises(RegistryError):
        registry.promote("m", "v1")


def test_rollback_cannot_reactivate_rejected_version(tmp_path):
    artifact_dir, _manifest = _artifact(tmp_path)
    registry = ModelRegistry(str(tmp_path / "registry.json"), allow_unsigned=True)
    registry.register("m", "v1", str(artifact_dir), fingerprint="d" * 64)
    registry.register("m", "v2", str(artifact_dir), fingerprint="e" * 64)
    evidence = {"unit_tests": True, "integration_tests": True, "security_critical": 0, "security_high": 0}
    registry.approve("m", "v1", "qa", evidence)
    registry.promote("m", "v1")
    registry.approve("m", "v2", "qa", evidence)
    registry.promote("m", "v2")
    rejected = registry.approve("m", "v1", "security", {**evidence, "security_high": 5})
    assert rejected.status is ModelStatus.REJECTED
    with pytest.raises(RegistryError):
        registry.rollback("m")


def test_signed_manifest_can_be_promoted_and_downgrade_is_rejected(tmp_path):
    pytest.importorskip("cryptography")
    from dynamic_moe_system.security.provenance import generate_keypair

    artifact_dir = tmp_path / "signed-model"
    artifact_dir.mkdir()
    (artifact_dir / "weights.safetensors").write_bytes(b"signed-weights")
    private_key, public_key = generate_keypair()
    manifest = build_manifest(
        str(artifact_dir),
        ["weights.safetensors"],
        model_id="signed",
        private_key_b64=private_key,
        signer="ci",
    )
    write_manifest(manifest, str(artifact_dir))
    registry = ModelRegistry(str(tmp_path / "registry.json"))
    registry.register("signed", "v1", str(artifact_dir), fingerprint="f" * 64, manifest_hash=manifest.manifest_hash)
    evidence = {"unit_tests": True, "integration_tests": True, "security_critical": 0, "security_high": 0}
    approved = registry.approve("signed", "v1", "qa", evidence, public_key_b64=public_key)
    assert approved.status is ModelStatus.APPROVED
    assert approved.signature_verified is True
    promoted = registry.promote("signed", "v1", public_key_b64=public_key)
    assert promoted.status is ModelStatus.ACTIVE
    # Downgrade: replace the signed manifest with an unsigned one.
    unsigned = build_manifest(str(artifact_dir), ["weights.safetensors"], model_id="signed")
    write_manifest(unsigned, str(artifact_dir))
    downgraded = registry.approve("signed", "v1", "qa", evidence, public_key_b64=public_key)
    assert downgraded.signature_verified is False


def test_unconfined_real_model_path_is_rejected(monkeypatch):
    from dynamic_moe_system.model_integration.loader import ModelMode, load_model
    from dynamic_moe_system.security.paths import UnsafePathError

    monkeypatch.delenv("DMOE_CHECKPOINT_ROOT", raising=False)
    with pytest.raises(UnsafePathError):
        load_model(ModelMode.REAL, model_id_or_path="/tmp")


def test_registry_security_config_wires_unsigned_policy(tmp_path):
    from dynamic_moe_system.config import SecurityConfig

    strict = ModelRegistry.from_security_config(str(tmp_path / "a.json"), SecurityConfig(signature_algorithm="ed25519"))
    assert strict.require_signature is True
    dev = ModelRegistry.from_security_config(str(tmp_path / "b.json"), SecurityConfig(signature_algorithm="none"))
    assert dev.require_signature is False
    assert dev.allow_unsigned is True
