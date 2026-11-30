"""Backward-compatible teacher facade.

New code should import from :mod:`dynamic_moe_system.teachers`.  This module
keeps the historical ``FrontierTeacherClient`` name while making the mode
explicit: ``mock_mode=True`` uses :class:`MockTeacher`; otherwise a real
:class:`ProductionTeacher` is required and configuration errors are raised
instead of silently fabricating synthetic answers.
"""

from __future__ import annotations

from dynamic_moe_system.teachers import (
    MockTeacher,
    ProductionTeacher,
    QualityFilter,
    StructuredTrainingPair,
    TeacherConfigurationError,
    TeacherDistillationResponse,
    TeacherInterface,
    TeacherUnavailableError,
)


class FrontierTeacherClient:
    """Deprecated facade over explicit teacher implementations."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gpt-4o",
        mock_mode: bool = False,
        min_quality_score: float = 0.70,
        timeout: float = 30.0,
        max_retries: int = 2,
        requests_per_minute: int = 60,
    ) -> None:
        self.mock_mode = bool(mock_mode)
        self.min_quality_score = min_quality_score
        if self.mock_mode:
            self._impl: TeacherInterface = MockTeacher(
                model_name="mock-teacher-v1", min_quality_score=min_quality_score
            )
            self.model_name = "mock-teacher-v1"
        else:
            self._impl = ProductionTeacher(
                api_key=api_key,
                model_name=model_name,
                timeout=timeout,
                max_retries=max_retries,
                requests_per_minute=requests_per_minute,
                min_quality_score=min_quality_score,
            )
            self.model_name = model_name

    @property
    def is_synthetic(self) -> bool:
        return self._impl.is_synthetic

    def distill(
        self, failed_query: str, context: str | None = None
    ) -> TeacherDistillationResponse:
        return self._impl.distill(failed_query=failed_query, context=context)


__all__ = [
    "FrontierTeacherClient",
    "MockTeacher",
    "ProductionTeacher",
    "QualityFilter",
    "StructuredTrainingPair",
    "TeacherConfigurationError",
    "TeacherDistillationResponse",
    "TeacherUnavailableError",
]
