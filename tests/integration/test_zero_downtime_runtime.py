"""Zero-downtime runtime: leases, shadow mode, atomic promotion, rollback."""

from __future__ import annotations

import threading

import pytest
import torch

from dynamic_moe_system.core.policies import PromotionEvidence, PromotionPolicy
from dynamic_moe_system.runtime import (
    CandidateMemoryError,
    InferencePlane,
    InferencePlaneError,
    PromotionRejected,
    VersionState,
    ZeroDowntimeController,
)
from dynamic_moe_system.test_pipeline import MockMoEModel


def _evidence(**overrides):
    payload = dict(
        baseline_quality=1.0,
        candidate_quality=1.02,
        baseline_loss=1.0,
        candidate_loss=0.99,
        shadow_samples=12,
        shadow_agreement=0.98,
        validation_dataset_id="holdout-v1",
        validation_dataset_holdout=True,
        unit_tests_passed=True,
        integration_tests_passed=True,
        security_critical=0,
        security_high=0,
        artifact_manifest_verified=True,
        signature_verified=True,
    )
    payload.update(overrides)
    return PromotionEvidence(**payload)


def test_inference_continues_while_candidate_trains_and_old_lease_drains():
    model = MockMoEModel(vocab_size=32, hidden_dim=8, num_experts=2)
    plane = InferencePlane(initial_model=model, max_retained_versions=3)
    controller = ZeroDowntimeController(plane, policy=PromotionPolicy(require_shadow=False))
    original_fingerprint = plane.current().fingerprint
    started = threading.Event()
    release = threading.Event()

    def train(candidate):
        started.set()
        release.wait(timeout=5)
        with torch.no_grad():
            next(candidate.parameters()).add_(0.01)
        return {"loss": 0.5}

    job = controller.train_candidate(train)
    assert started.wait(timeout=5)
    # Old lease represents an in-flight request.
    lease = plane.acquire()
    old_version = lease.version
    # Inference keeps working while the candidate trains.
    for _ in range(10):
        assert plane.execute(lambda candidate: 42) == 42
    assert plane.current().fingerprint == original_fingerprint
    release.set()
    controller.wait(timeout=10)
    assert controller.status()["status"] == "SUCCEEDED"
    decision = controller.evaluate_and_promote(_evidence())
    assert decision.status.value == "PASS"
    assert plane.current().version_id == job.version_id
    assert old_version.state is VersionState.DRAINING
    lease.__exit__(None, None, None)
    assert old_version.state is VersionState.ARCHIVED
    assert plane.rollback().version_id == old_version.version_id


def test_policy_rejects_candidate_and_keeps_active():
    model = MockMoEModel(vocab_size=32, hidden_dim=8, num_experts=2)
    plane = InferencePlane(initial_model=model)
    controller = ZeroDowntimeController(plane)
    active_version = plane.current().version_id
    controller.train_candidate(lambda candidate: {"loss": 1.0})
    controller.wait(timeout=5)
    decision = controller.evaluate_and_promote(_evidence(candidate_quality=0.5))
    assert decision.status.value == "FAIL"
    assert plane.current().version_id == active_version


def test_in_place_mutation_of_candidate_is_detected():
    model = MockMoEModel(vocab_size=32, hidden_dim=8, num_experts=2)
    plane = InferencePlane(initial_model=model)
    candidate = plane.register_candidate(torch.nn.Linear(2, 2))
    candidate.model.weight.data.add_(1.0)
    with pytest.raises(PromotionRejected):
        plane.promote(candidate.version_id, force=True)


def test_shadow_comparison_never_changes_active():
    model = MockMoEModel(vocab_size=32, hidden_dim=8, num_experts=2)
    plane = InferencePlane(initial_model=model)
    active = plane.current().version_id
    candidate = plane.register_candidate(torch.nn.Linear(2, 2))
    result = plane.shadow(candidate.version_id, lambda candidate_model: 7, agreement=lambda a, b: 1.0 if a == b else 0.0)
    assert result.candidate_output == 7
    assert plane.current().version_id == active
    assert result.agreement == 1.0


def test_candidate_memory_budget_rejects_before_clone():
    model = MockMoEModel(vocab_size=32, hidden_dim=8, num_experts=2)
    plane = InferencePlane(initial_model=model)
    controller = ZeroDowntimeController(plane, max_candidate_bytes=8)
    with pytest.raises(CandidateMemoryError):
        controller.create_candidate()
    assert plane.stats().promotions == 0


def test_retired_version_cannot_acquire_new_leases():
    model = MockMoEModel(vocab_size=32, hidden_dim=8, num_experts=2)
    plane = InferencePlane(initial_model=model)
    candidate = plane.register_candidate(torch.nn.Linear(2, 2))
    plane.promote(candidate.version_id, force=True)
    plane.rollback()
    with pytest.raises(InferencePlaneError):
        plane.acquire(candidate.version_id)
