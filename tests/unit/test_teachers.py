"""P0.2: mock/production teacher separation."""

from __future__ import annotations

import pytest

from dynamic_moe_system.teachers import (
    MockTeacher,
    ProductionTeacher,
    StructuredTrainingPair,
    TeacherConfigurationError,
    TeacherDistillationResponse,
    TeacherUnavailableError,
)


def test_mock_teacher_is_labeled_synthetic():
    response = MockTeacher().distill("How do CUDA warps execute?")
    assert response.is_synthetic is True
    assert response.provenance == "mock"
    assert response.teacher_type == "mock"
    assert response.validation_status == "synthetic_template"
    assert response.immediate_answer.startswith("[SYNTHETIC MOCK RESPONSE]")
    assert all(pair.answer for pair in response.training_pairs)


def test_production_teacher_requires_credentials(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(TeacherConfigurationError):
        ProductionTeacher()


class _FailingParse:
    def parse(self, **kwargs):
        raise RuntimeError("simulated timeout with sk-SECRET123456789")


class _FailingBeta:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": _FailingParse()})()


class _FailingClient:
    def __init__(self):
        self.beta = _FailingBeta()


def test_production_teacher_does_not_fall_back_to_synthetic(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda *_: None)
    teacher = ProductionTeacher(
        client=_FailingClient(),
        max_retries=2,
        requests_per_minute=1000,
    )
    with pytest.raises(TeacherUnavailableError) as excinfo:
        teacher.distill("How do I optimise a CUDA kernel?")
    message = str(excinfo.value)
    assert "SECRET" not in message
    assert "MOCK" not in message.upper()


class _ParsedMessage:
    def __init__(self, parsed):
        self.parsed = parsed
        self.content = None


class _Choice:
    def __init__(self, parsed):
        self.message = _ParsedMessage(parsed)


class _Completion:
    def __init__(self, parsed):
        self.choices = [_Choice(parsed)]


class _SuccessParse:
    def parse(self, **kwargs):
        payload = TeacherDistillationResponse(
            immediate_answer="A technically precise answer.",
            concept_domain="cuda_optimization",
            rationale_summary="Verified reasoning summary.",
            quality_score=0.9,
            training_pairs=[
                StructuredTrainingPair(
                    prompt="Question about coalescing?",
                    answer="Use consecutive addresses per warp.",
                    quality_score=0.9,
                    verification="unit test",
                )
            ],
        )
        return _Completion(payload)


class _SuccessBeta:
    def __init__(self):
        self.chat = type("Chat", (), {"completions": _SuccessParse()})()


class _SuccessClient:
    def __init__(self):
        self.beta = _SuccessBeta()


def test_production_teacher_labels_provenance():
    teacher = ProductionTeacher(client=_SuccessClient(), requests_per_minute=1000)
    response = teacher.distill("How do I optimise a CUDA kernel?")
    assert response.provenance == "production"
    assert response.is_synthetic is False
    assert response.teacher_type == "production"
    assert response.validation_status == "schema_and_quality_validated"
