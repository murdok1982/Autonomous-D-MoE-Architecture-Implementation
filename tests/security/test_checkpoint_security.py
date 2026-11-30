"""Security regressions for paths, checkpoints and secrets."""

from __future__ import annotations

import os

import pytest
import torch

from dynamic_moe_system.model_integration.loader import ModelMode, load_model
from dynamic_moe_system.security.paths import (
    CheckpointIntegrityError,
    UnsafePathError,
    redact_secrets,
    resolve_under_root,
    safe_torch_load,
    validate_checkpoint_path,
)


def test_path_traversal_is_rejected(tmp_path):
    with pytest.raises(UnsafePathError):
        resolve_under_root(tmp_path, "../etc/passwd")
    with pytest.raises(UnsafePathError):
        resolve_under_root(tmp_path, "safe/../../etc/passwd")


def test_outside_allowed_root_is_rejected(tmp_path):
    root = tmp_path / "checkpoints"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    with pytest.raises(UnsafePathError):
        validate_checkpoint_path(str(outside), allowed_roots=[str(root)])


def test_disallowed_suffix_is_rejected(tmp_path):
    path = tmp_path / "payload.exe"
    path.write_bytes(b"MZ")
    with pytest.raises(UnsafePathError):
        validate_checkpoint_path(str(path))


def test_safe_torch_load_rejects_arbitrary_pickles(tmp_path):
    class Evil:
        def __reduce__(self):
            return (os.system, ("echo pwned",))

    path = tmp_path / "evil.pt"
    torch.save({"payload": Evil()}, path)
    with pytest.raises(CheckpointIntegrityError):
        safe_torch_load(str(path))


def test_safe_torch_load_accepts_tensor_state(tmp_path):
    path = tmp_path / "ok.pt"
    torch.save({"weight": torch.ones(2, 2)}, path)
    loaded = safe_torch_load(str(path))
    assert torch.equal(loaded["weight"], torch.ones(2, 2))


def test_secret_redaction():
    payload = "api_key=sk-abcdefgh12345678 and Authorization: Bearer supersecret"
    redacted = redact_secrets(payload)
    assert "sk-abcdefgh12345678" not in redacted
    assert "supersecret" not in redacted
    assert "REDACTED" in redacted


def test_loader_rejects_checkpoint_outside_allowed_root(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(UnsafePathError):
        load_model(ModelMode.REAL, model_id_or_path=str(outside), allowed_roots=[str(allowed)])
