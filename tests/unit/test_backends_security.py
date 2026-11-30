"""Truthful backend capabilities and supply-chain scanning."""

from __future__ import annotations

import pytest

from dynamic_moe_system.runtime.backends import (
    UnsupportedBackendOperation,
    assert_operation_supported,
    describe_backend,
)
from dynamic_moe_system.runtime.vllm_adapter import VLLMControlPlane, VLLMUnavailable, probe_vllm
from dynamic_moe_system.security.scanner import generate_sbom, scan_secrets


def test_backend_capabilities_are_explicit_and_conservative():
    eager = describe_backend("torch_eager")
    assert eager.atomic_version_pointer_swap is True
    assert eager.kv_cache_preserved_on_swap is False
    assert eager.in_place_weight_update is False
    assert eager.tested_here is True
    compiled = describe_backend("torch_compile")
    assert compiled.torch_compile_recompile_required is True
    assert compiled.tested_here is False
    vllm = describe_backend("vllm")
    assert vllm.expert_parallel is True
    assert vllm.tested_here is False
    with pytest.raises(UnsupportedBackendOperation):
        assert_operation_supported("torch_eager", "kv_cache_preservation")


def test_vllm_adapter_never_fakes_an_engine():
    status = probe_vllm()
    assert status.installed is False or status.version is not None
    adapter = VLLMControlPlane(engine_factory=None)
    with pytest.raises(VLLMUnavailable):
        adapter.build_engine("model")
    with pytest.raises(VLLMUnavailable):
        adapter.generate(["hello"])


def test_secret_scanner_and_sbom(tmp_path):
    (tmp_path / "leak.py").write_text('KEY = "sk-' + "a" * 32 + '"\n', encoding="utf-8")
    (tmp_path / "test_fixture.py").mkdir(parents=True, exist_ok=True)
    findings = scan_secrets(str(tmp_path))
    assert findings
    assert findings[0].kind == "openai_key"
    # Test paths are explicitly allow-listed.
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "fixture.py").write_text('KEY = "sk-' + "b" * 32 + '"\n', encoding="utf-8")
    assert len(scan_secrets(str(tmp_path))) == 1
    sbom = generate_sbom(str(tmp_path / "sbom.json"))
    assert sbom["bomFormat"] == "CycloneDX"
    assert sbom["components"]
