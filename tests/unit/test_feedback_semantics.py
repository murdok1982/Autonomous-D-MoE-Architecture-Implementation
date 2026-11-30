"""P0.6: tri-state user feedback semantics."""

import inspect

import pytest

from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem
from dynamic_moe_system.telemetry_and_buffer import NoveltyDetector


def test_none_feedback_is_not_rejection():
    detector = NoveltyDetector()
    score_none, novel_none, reason_none = detector.calculate_composite_novelty(
        perplexity=1.0, router_entropy=0.1, confidence=0.99, user_feedback=None
    )
    assert novel_none is False
    assert "negative" not in reason_none.lower()
    assert score_none < 0.6


def test_explicit_negative_feedback_vetoes():
    detector = NoveltyDetector()
    score, novel, reason = detector.calculate_composite_novelty(
        perplexity=1.0, router_entropy=0.1, confidence=0.99, user_feedback=False
    )
    assert novel is True
    assert score == 1.0
    assert "negative" in reason.lower()


def test_positive_feedback_reduces_pressure():
    detector = NoveltyDetector()
    base, _, _ = detector.calculate_composite_novelty(
        perplexity=1.0, router_entropy=0.1, confidence=0.99, user_feedback=None
    )
    positive, _, _ = detector.calculate_composite_novelty(
        perplexity=1.0, router_entropy=0.1, confidence=0.99, user_feedback=True
    )
    assert positive <= base


def test_invalid_feedback_type_is_rejected():
    detector = NoveltyDetector()
    with pytest.raises(TypeError):
        detector.calculate_composite_novelty(perplexity=1.0, user_feedback="yes")  # type: ignore[arg-type]


def test_orchestrator_defaults_to_no_feedback():
    signature = inspect.signature(SelfEvolvingMoESystem.process_query)
    assert signature.parameters["user_feedback"].default is None
