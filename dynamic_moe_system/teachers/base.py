"""Teacher interface and errors."""

from __future__ import annotations

from abc import ABC, abstractmethod

from dynamic_moe_system.teachers.schemas import TeacherDistillationResponse


class TeacherError(RuntimeError):
    """Base teacher error."""


class TeacherConfigurationError(TeacherError):
    """Configuration/credential problem; retrying cannot help."""


class TeacherUnavailableError(TeacherError):
    """The external teacher could not provide a valid response."""


class TeacherResponseValidationError(TeacherError):
    """The teacher returned a response that failed schema/quality validation."""


class TeacherInterface(ABC):
    provider: str = "unknown"
    is_synthetic: bool = True

    @abstractmethod
    def distill(
        self,
        failed_query: str,
        context: str | None = None,
    ) -> TeacherDistillationResponse:
        """Return a structured distillation response with explicit provenance."""
