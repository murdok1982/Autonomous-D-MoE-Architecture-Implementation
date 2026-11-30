"""Teacher schemas and quality filtering shared by mock and production teachers."""

from __future__ import annotations

import hashlib
import time
from typing import Any

from pydantic import BaseModel, Field


class StructuredTrainingPair(BaseModel):
    prompt: str = Field(..., min_length=5)
    answer: str = Field(..., min_length=5)
    task_type: str = Field(default="general_qa")
    key_facts: list[str] = Field(default_factory=list)
    verification: str = Field(default="unverified")
    rationale_summary: str = Field(default="")
    quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    thought_process: str | None = Field(default=None)
    completion: str | None = Field(default=None)

    def model_post_init(self, __context: Any) -> None:
        if not self.completion:
            object.__setattr__(self, "completion", self.answer)
        if self.thought_process is None:
            object.__setattr__(
                self,
                "thought_process",
                self.rationale_summary or "Direct structured supervision (no private chain-of-thought).",
            )


class TeacherDistillationResponse(BaseModel):
    immediate_answer: str = Field(..., min_length=5)
    concept_domain: str = Field(..., min_length=3)
    rationale_summary: str = Field(default="")
    quality_score: float | None = Field(default=None, ge=0.0, le=1.0)
    training_pairs: list[StructuredTrainingPair] = Field(..., min_length=1)

    # Provenance is mandatory so a mock response can never masquerade as a
    # frontier-model response.
    provenance: str = Field(default="unknown")
    is_synthetic: bool = Field(default=True)
    teacher_model: str = Field(default="unknown")
    teacher_type: str = Field(default="unknown")  # mock | production
    retrieved_at: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    validation_status: str = Field(default="unvalidated")

    def provenance_dict(self) -> dict[str, Any]:
        return {
            "provenance": self.provenance,
            "is_synthetic": self.is_synthetic,
            "teacher_model": self.teacher_model,
            "teacher_type": self.teacher_type,
            "retrieved_at": self.retrieved_at,
            "validation_status": self.validation_status,
        }


class QualityFilter:
    """Reject empty, evasive, low-quality or duplicated pairs."""

    REJECTION_PHRASES = (
        "no puedo responder",
        "as an ai",
        "i cannot help",
        "i'm unable to",
    )

    @staticmethod
    def is_valid_pair(pair: StructuredTrainingPair, min_quality: float = 0.70) -> tuple[bool, str]:
        if len(pair.prompt.strip()) < 5:
            return False, "Prompt too short or empty"
        if len(pair.answer.strip()) < 5:
            return False, "Answer too short or empty"
        if pair.quality_score is not None and pair.quality_score < min_quality:
            return False, f"Quality below threshold ({pair.quality_score:.2f} < {min_quality:.2f})"
        low_answer = pair.answer.lower()
        if any(phrase in low_answer for phrase in QualityFilter.REJECTION_PHRASES):
            return False, "Rejected by evasion phrase"
        return True, "Valid"

    @classmethod
    def filter_and_deduplicate(
        cls, pairs: list[StructuredTrainingPair], min_quality: float = 0.70
    ) -> list[StructuredTrainingPair]:
        seen: set[str] = set()
        valid: list[StructuredTrainingPair] = []
        for pair in pairs:
            ok, _ = cls.is_valid_pair(pair, min_quality=min_quality)
            if not ok:
                continue
            normalized = "".join(pair.prompt.casefold().split())
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            if digest in seen:
                continue
            seen.add(digest)
            valid.append(pair)
        return valid
