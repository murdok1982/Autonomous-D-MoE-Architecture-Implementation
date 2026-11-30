"""Immutable model versions and reference-counted leases."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch.nn as nn

from dynamic_moe_system.persistence.integrity import ParameterIntegrityVerifier


class VersionState(str, Enum):
    CANDIDATE = "CANDIDATE"
    ACTIVE = "ACTIVE"
    DRAINING = "DRAINING"
    ARCHIVED = "ARCHIVED"
    ROLLED_BACK = "ROLLED_BACK"


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass
class ModelVersion:
    version_id: str
    model: nn.Module
    fingerprint: str
    metadata: dict[str, Any] = field(default_factory=dict)
    state: VersionState = VersionState.CANDIDATE
    created_at: str = field(default_factory=utc_now)
    leases: int = 0
    total_requests: int = 0
    evaluation: dict[str, float] = field(default_factory=dict)
    shadow_samples: int = 0
    shadow_agreement: float | None = None

    @property
    def is_active(self) -> bool:
        return self.state is VersionState.ACTIVE

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "fingerprint": self.fingerprint,
            "metadata": dict(self.metadata),
            "state": self.state.value,
            "created_at": self.created_at,
            "leases": self.leases,
            "total_requests": self.total_requests,
            "evaluation": dict(self.evaluation),
            "shadow_samples": self.shadow_samples,
            "shadow_agreement": self.shadow_agreement,
        }


def model_fingerprint(model: nn.Module) -> str:
    """Exact parameter fingerprint (names, shapes, dtypes, bytes)."""
    return ParameterIntegrityVerifier.capture(model).model_digest


def new_version(
    model: nn.Module,
    metadata: dict[str, Any] | None = None,
    fingerprint: str | None = None,
) -> ModelVersion:
    return ModelVersion(
        version_id=f"v-{uuid.uuid4().hex[:16]}",
        model=model,
        fingerprint=fingerprint or model_fingerprint(model),
        metadata=dict(metadata or {}),
    )
