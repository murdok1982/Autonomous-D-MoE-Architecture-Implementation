"""Scientific validation states for D-MoE 2.0.

Claiming more than the available evidence is a defect.  Every experiment and
report must be classified with one of these states and include the evidence and
limitations that justify it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ValidationStatus(str, Enum):
    NOT_TESTED = "NOT_TESTED"
    UNIT_TESTED = "UNIT_TESTED"
    INTEGRATION_TESTED = "INTEGRATION_TESTED"
    SYNTHETICALLY_VALIDATED = "SYNTHETICALLY_VALIDATED"
    REAL_MODEL_VALIDATED = "REAL_MODEL_VALIDATED"
    BENCHMARK_VALIDATED = "BENCHMARK_VALIDATED"
    PRODUCTION_READY = "PRODUCTION_READY"


_ORDER: dict[ValidationStatus, int] = {status: i for i, status in enumerate(ValidationStatus)}


REQUIREMENTS: dict[ValidationStatus, dict[str, str]] = {
    ValidationStatus.NOT_TESTED: {"description": "No executable evidence exists."},
    ValidationStatus.UNIT_TESTED: {"tests": "Unit tests pass for the isolated component."},
    ValidationStatus.INTEGRATION_TESTED: {"tests": "Integration tests pass across module boundaries."},
    ValidationStatus.SYNTHETICALLY_VALIDATED: {
        "model": "Synthetic/mock model or randomly initialised architecture.",
        "datasets": "Synthetic datasets only; must be labelled as such.",
    },
    ValidationStatus.REAL_MODEL_VALIDATED: {
        "checkpoint": "A pre-trained checkpoint was loaded and its weight fingerprint verified.",
        "tokenizer": "A compatible tokenizer was loaded or the limitation was recorded.",
        "datasets": "Synthetic datasets may be used but must be declared.",
    },
    ValidationStatus.BENCHMARK_VALIDATED: {
        "checkpoint": "Pre-trained checkpoint verified.",
        "datasets": "Versioned held-out split with contamination and duplicate checks.",
        "runs": "At least three seeds and reported confidence intervals.",
    },
    ValidationStatus.PRODUCTION_READY: {
        "checkpoint": "Verified pre-trained checkpoint.",
        "datasets": "Versioned held-out evaluation.",
        "security": "0 CRITICAL / 0 HIGH open findings.",
        "operations": "Documented deployment, rollback and monitoring evidence.",
        "human_review": "Independent scientific review of claims and limitations.",
    },
}


class ValidationClaimError(ValueError):
    """Raised when evidence does not support the requested validation state."""


@dataclass
class ValidationEvidence:
    model_mode: str = "synthetic"  # "synthetic" | "real_model"
    checkpoint_verified: bool = False
    tokenizer_compatible: bool = False
    dataset_provenance: str = "synthetic"
    dataset_versioned_holdout: bool = False
    unit_tests: bool = False
    integration_tests: bool = False
    multiple_seeds: bool = False
    security_clean: bool = False
    human_review: bool = False

    def to_dict(self) -> dict[str, object]:
        return dict(self.__dict__)


def maximum_status(evidence: ValidationEvidence) -> ValidationStatus:
    """Return the strongest status the evidence can honestly support."""
    if not evidence.unit_tests and not evidence.integration_tests:
        return ValidationStatus.NOT_TESTED
    if evidence.unit_tests and not evidence.integration_tests:
        return ValidationStatus.UNIT_TESTED
    if evidence.model_mode != "real_model" or not evidence.checkpoint_verified:
        return ValidationStatus.SYNTHETICALLY_VALIDATED
    if not (evidence.dataset_versioned_holdout and evidence.multiple_seeds):
        return ValidationStatus.REAL_MODEL_VALIDATED
    if not evidence.security_clean:
        return ValidationStatus.BENCHMARK_VALIDATED
    if evidence.human_review:
        return ValidationStatus.PRODUCTION_READY
    return ValidationStatus.BENCHMARK_VALIDATED


def assert_claim(claimed: ValidationStatus, evidence: ValidationEvidence) -> None:
    """Reject a claim that outranks the available evidence."""
    allowed = maximum_status(evidence)
    if _ORDER[claimed] > _ORDER[allowed]:
        raise ValidationClaimError(
            f"Cannot claim {claimed.value}: evidence only supports {allowed.value}."
        )


@dataclass
class ValidationReport:
    status: ValidationStatus
    evidence: ValidationEvidence
    model_id: str = "unknown"
    dataset_ids: list[str] = field(default_factory=list)
    hardware: dict[str, object] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    tested: list[str] = field(default_factory=list)
    not_tested: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "evidence": self.evidence.to_dict(),
            "model_id": self.model_id,
            "dataset_ids": list(self.dataset_ids),
            "hardware": dict(self.hardware),
            "metrics": dict(self.metrics),
            "limitations": list(self.limitations),
            "tested": list(self.tested),
            "not_tested": list(self.not_tested),
        }


def status_from_string(value: str) -> ValidationStatus:
    try:
        return ValidationStatus(value)
    except ValueError as exc:
        raise ValidationClaimError(f"Unknown validation status: {value!r}") from exc
