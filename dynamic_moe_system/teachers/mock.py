"""Deterministic mock teacher, exclusively for tests and synthetic mode."""

from __future__ import annotations

from dynamic_moe_system.teachers.base import TeacherInterface
from dynamic_moe_system.teachers.schemas import (
    QualityFilter,
    StructuredTrainingPair,
    TeacherDistillationResponse,
)


class MockTeacher(TeacherInterface):
    """Deterministic synthetic teacher.

    Every response is labelled ``is_synthetic=True`` and ``provenance="mock"``.
    It must never be used to support a real-model or production claim.
    """

    provider = "mock"
    is_synthetic = True

    def __init__(self, model_name: str = "mock-teacher-v1", min_quality_score: float = 0.70) -> None:
        self.model_name = model_name
        self.min_quality_score = min_quality_score

    def distill(self, failed_query: str, context: str | None = None) -> TeacherDistillationResponse:
        domain_tag = "domain_" + "".join(c for c in failed_query[:20] if c.isalnum()).lower()
        if domain_tag == "domain_":
            domain_tag = "domain_general"

        pairs: list[StructuredTrainingPair] = [
            StructuredTrainingPair(
                prompt=f"Explain the core principles behind: {failed_query}",
                answer=(
                    f"A structured answer for '{failed_query}' requires explicit assumptions, "
                    f"a reproducible procedure and a verification step. Domain: {domain_tag}."
                ),
                task_type="conceptual_understanding",
                key_facts=["Explicit assumptions", "Reproducible procedure", "Verification"],
                verification="Synthetic template - not independently verified",
                rationale_summary="Synthetic mock supervision.",
                quality_score=0.75,
            ),
            StructuredTrainingPair(
                prompt=f"Design a verifiable solution for: {failed_query}",
                answer=(
                    f"1) Define inputs and outputs for '{failed_query}'. 2) Implement a minimal "
                    "solution. 3) Add automated tests covering success and failure paths."
                ),
                task_type="technical_implementation",
                key_facts=["Inputs/outputs", "Minimal implementation", "Tests"],
                verification="Synthetic template - not independently verified",
                rationale_summary="Synthetic mock supervision.",
                quality_score=0.75,
            ),
            StructuredTrainingPair(
                prompt=f"List the critical risks when solving: {failed_query}",
                answer=(
                    f"The main risks are unverified assumptions and silent regressions. "
                    f"Mitigate them with explicit checks and rollback for '{failed_query}'."
                ),
                task_type="risk_analysis",
                key_facts=["Unverified assumptions", "Silent regressions", "Rollback"],
                verification="Synthetic template - not independently verified",
                rationale_summary="Synthetic mock supervision.",
                quality_score=0.75,
            ),
            StructuredTrainingPair(
                prompt=f"Write a short verification plan for: {failed_query}",
                answer=(
                    "Define expected behaviour, add a regression test, run it on a clean "
                    "environment and record the exact command and result."
                ),
                task_type="verification_plan",
                key_facts=["Expected behaviour", "Regression test", "Recorded evidence"],
                verification="Synthetic template - not independently verified",
                rationale_summary="Synthetic mock supervision.",
                quality_score=0.75,
            ),
        ]

        filtered = QualityFilter.filter_and_deduplicate(pairs, min_quality=self.min_quality_score)
        if not filtered:
            # Mock generation is deterministic and must remain valid; this is a
            # programming error rather than a reason to fabricate better data.
            raise RuntimeError("MockTeacher produced no valid pairs; check template quality.")

        return TeacherDistillationResponse(
            immediate_answer=(
                f"[SYNTHETIC MOCK RESPONSE] Structured supervision for '{failed_query}'. "
                "This response was generated locally and is not a frontier-model answer."
            ),
            concept_domain=domain_tag,
            rationale_summary="Deterministic mock supervision for tests/synthetic mode.",
            quality_score=0.75,
            training_pairs=filtered,
            provenance="mock",
            is_synthetic=True,
            teacher_model=self.model_name,
            teacher_type="mock",
            validation_status="synthetic_template",
        )
