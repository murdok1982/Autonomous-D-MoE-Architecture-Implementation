"""P0.7: experience records require evidence."""

import os
import tempfile

import pytest
from pydantic import ValidationError

from dynamic_moe_system.telemetry_and_buffer import ExperienceBuffer, ExperienceRecord


def test_defaults_do_not_invent_quality_or_validation():
    record = ExperienceRecord(prompt="A valid prompt", answer="A valid answer")
    assert record.validated is False
    assert record.quality_score is None
    assert record.teacher is None
    assert record.provenance == "unknown"
    assert record.validation_method is None
    assert record.schema_version == 3


def test_validated_requires_method_and_provenance():
    with pytest.raises(ValidationError):
        ExperienceRecord(
            prompt="A valid prompt",
            answer="A valid answer",
            validated=True,
        )


def test_explicit_conflict_rejected():
    with pytest.raises(ValidationError):
        ExperienceRecord(
            prompt="A valid prompt",
            answer="A valid answer",
            validated=True,
            validation_method="unit_test",
            provenance="unknown",
        )


def test_buffer_marks_caller_assertion_explicitly():
    with tempfile.TemporaryDirectory() as tmp:
        buffer = ExperienceBuffer(os.path.join(tmp, "buffer.jsonl"))
        assert buffer.add_sample("A valid prompt", "A valid answer", domain="test")
        record = buffer.get_all()[0]
        assert record["validated"] is True
        assert record["quality_score"] is None
        assert record["validation_method"] == "caller_asserted"
        assert record["provenance"] == "local_caller"
        assert record["created_at"]
