"""Promotion, governance and quality-gate policies.

No autonomous component may promote a model or expert directly.  Every
mutation must produce a :class:`PolicyDecision` that cites measured evidence.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class GateStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NOT_EVALUATED = "NOT_EVALUATED"


@dataclass
class GateResult:
    name: str
    status: GateStatus
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status.value,
            "reason": self.reason,
            "details": dict(self.details),
        }


@dataclass
class PromotionEvidence:
    """Evidence required to promote a candidate model or expert."""

    baseline_quality: float | None = None
    candidate_quality: float | None = None
    baseline_loss: float | None = None
    candidate_loss: float | None = None
    shadow_samples: int = 0
    shadow_agreement: float | None = None
    validation_dataset_id: str | None = None
    validation_dataset_holdout: bool = False
    unit_tests_passed: bool = False
    integration_tests_passed: bool = False
    security_critical: int = 0
    security_high: int = 0
    artifact_manifest_verified: bool = False
    signature_verified: bool = False
    human_approved: bool = False
    human_approver: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class PromotionPolicy:
    """Configurable, conservative promotion gate."""

    min_quality_improvement: float = 0.0
    max_acceptable_regression: float = 0.02
    require_shadow: bool = False
    min_shadow_samples: int = 10
    require_holdout_dataset: bool = True
    require_manifest: bool = True
    require_signature: bool = True
    require_tests: bool = True
    require_security_clean: bool = True
    allow_human_override: bool = False

    def evaluate(self, evidence: PromotionEvidence) -> GateResult:
        checks: list[GateResult] = []

        if self.require_tests:
            tests_ok = evidence.unit_tests_passed and evidence.integration_tests_passed
            checks.append(
                GateResult(
                    "tests",
                    GateStatus.PASS if tests_ok else GateStatus.FAIL,
                    "" if tests_ok else "unit and integration tests must pass",
                )
            )
        if self.require_holdout_dataset:
            holdout = bool(evidence.validation_dataset_id) and evidence.validation_dataset_holdout
            checks.append(
                GateResult(
                    "holdout_dataset",
                    GateStatus.PASS if holdout else GateStatus.FAIL,
                    "" if holdout else "an independent holdout validation dataset is required",
                )
            )
        quality_ok = (
            evidence.baseline_quality is not None
            and evidence.candidate_quality is not None
            and evidence.candidate_quality >= evidence.baseline_quality + self.min_quality_improvement
        )
        checks.append(
            GateResult(
                "quality_improvement",
                GateStatus.PASS if quality_ok else GateStatus.FAIL,
                ""
                if quality_ok
                else (
                    "candidate quality must improve by at least "
                    f"{self.min_quality_improvement} (baseline={evidence.baseline_quality}, "
                    f"candidate={evidence.candidate_quality})"
                ),
            )
        )
        if evidence.baseline_loss is not None and evidence.candidate_loss is not None:
            max_loss = evidence.baseline_loss * (1.0 + self.max_acceptable_regression)
            loss_ok = evidence.candidate_loss <= max_loss
            checks.append(
                GateResult(
                    "loss_regression",
                    GateStatus.PASS if loss_ok else GateStatus.FAIL,
                    ""
                    if loss_ok
                    else f"candidate loss {evidence.candidate_loss:.6f} exceeds {max_loss:.6f}",
                )
            )
        if self.require_shadow:
            shadow_ok = evidence.shadow_samples >= self.min_shadow_samples
            checks.append(
                GateResult(
                    "shadow_validation",
                    GateStatus.PASS if shadow_ok else GateStatus.FAIL,
                    ""
                    if shadow_ok
                    else f"need {self.min_shadow_samples} shadow samples, got {evidence.shadow_samples}",
                )
            )
        if self.require_manifest:
            checks.append(
                GateResult(
                    "artifact_manifest",
                    GateStatus.PASS if evidence.artifact_manifest_verified else GateStatus.FAIL,
                    "" if evidence.artifact_manifest_verified else "artifact manifest not verified",
                )
            )
        if self.require_signature:
            checks.append(
                GateResult(
                    "signature",
                    GateStatus.PASS if evidence.signature_verified else GateStatus.FAIL,
                    "" if evidence.signature_verified else "artifact signature not verified",
                )
            )
        if self.require_security_clean:
            clean = evidence.security_critical == 0 and evidence.security_high == 0
            checks.append(
                GateResult(
                    "security",
                    GateStatus.PASS if clean else GateStatus.FAIL,
                    ""
                    if clean
                    else f"{evidence.security_critical} CRITICAL / {evidence.security_high} HIGH findings",
                )
            )

        failures = [check for check in checks if check.status is GateStatus.FAIL]
        human_override = (
            self.allow_human_override
            and evidence.human_approved
            and bool(evidence.human_approver)
        )
        if failures and human_override:
            return GateResult(
                "promotion_policy",
                GateStatus.PASS,
                f"human override approved by {evidence.human_approver} despite failing gates",
                {
                    "checks": [check.to_dict() for check in checks],
                    "override": True,
                    "approver": evidence.human_approver,
                },
            )
        if failures and evidence.human_approved and not self.allow_human_override:
            failures.append(
                GateResult(
                    "human_override",
                    GateStatus.FAIL,
                    "human override is disabled by policy",
                )
            )
        status = GateStatus.FAIL if failures else GateStatus.PASS
        return GateResult(
            "promotion_policy",
            status,
            "; ".join(check.reason for check in failures),
            {"checks": [check.to_dict() for check in checks]},
        )


@dataclass
class PolicyDecision:
    decision_id: str
    subject: str
    decision: GateStatus
    policy: str
    reasons: list[str]
    evidence: dict[str, Any]
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    human_approved: bool = False

    @property
    def allowed(self) -> bool:
        return self.decision is GateStatus.PASS

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "subject": self.subject,
            "decision": self.decision.value,
            "policy": self.policy,
            "reasons": list(self.reasons),
            "evidence": dict(self.evidence),
            "created_at": self.created_at,
            "human_approved": self.human_approved,
        }
