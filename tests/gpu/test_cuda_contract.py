"""GPU-only contract tests. Skipped unless CUDA is available."""

from __future__ import annotations

import pytest
import torch

pytestmark = pytest.mark.gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_cuda_environment_is_reported_truthfully():
    from dynamic_moe_system.hardware import detect_hardware

    profile = detect_hardware()
    assert profile.cuda_available is True
    assert profile.device_type == "cuda"
    assert profile.vram_total_mb > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_inference_plane_leases_on_cuda():
    from dynamic_moe_system.runtime import InferencePlane

    model = torch.nn.Linear(4, 4).cuda()
    plane = InferencePlane(initial_model=model)
    with plane.acquire() as version:
        output = version.model(torch.ones(1, 4, device="cuda"))
    assert output.shape == (1, 4)
    assert plane.current().leases == 0
