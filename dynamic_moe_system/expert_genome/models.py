"""Pydantic schemas for the Expert Genome System."""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class GenomeState(str, Enum):
    CREATED = "CREATED"
    TRAINING = "TRAINING"
    CANDIDATE = "CANDIDATE"
    SHADOW_VALIDATION = "SHADOW_VALIDATION"
    APPROVED = "APPROVED"
    ACTIVE = "ACTIVE"
    DEGRADED = "DEGRADED"
    ARCHIVED = "ARCHIVED"
    ROLLED_BACK = "ROLLED_BACK"


VALID_GENOME_TRANSITIONS: dict[GenomeState, set[GenomeState]] = {
    GenomeState.CREATED: {GenomeState.TRAINING, GenomeState.CANDIDATE, GenomeState.ARCHIVED},
    GenomeState.TRAINING: {GenomeState.CANDIDATE, GenomeState.DEGRADED, GenomeState.ARCHIVED},
    GenomeState.CANDIDATE: {
        GenomeState.SHADOW_VALIDATION,
        GenomeState.APPROVED,
        GenomeState.TRAINING,
        GenomeState.ARCHIVED,
    },
    GenomeState.SHADOW_VALIDATION: {
        GenomeState.APPROVED,
        GenomeState.DEGRADED,
        GenomeState.ROLLED_BACK,
        GenomeState.ARCHIVED,
    },
    GenomeState.APPROVED: {GenomeState.ACTIVE, GenomeState.ARCHIVED, GenomeState.ROLLED_BACK},
    GenomeState.ACTIVE: {
        GenomeState.DEGRADED,
        GenomeState.ARCHIVED,
        GenomeState.ROLLED_BACK,
        GenomeState.SHADOW_VALIDATION,
    },
    GenomeState.DEGRADED: {GenomeState.ROLLED_BACK, GenomeState.TRAINING, GenomeState.ARCHIVED},
    GenomeState.ARCHIVED: {GenomeState.ROLLED_BACK, GenomeState.ACTIVE},
    GenomeState.ROLLED_BACK: {GenomeState.ARCHIVED, GenomeState.TRAINING, GenomeState.ACTIVE},
}

# States from which the external world may reference an expert for inference.
SERVING_STATES = {GenomeState.ACTIVE, GenomeState.DEGRADED}


class GenomeTransitionError(ValueError):
    """Raised for an illegal genome lifecycle transition."""


class _GenomeModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ArtifactReference(_GenomeModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)
    format: Literal["safetensors", "pt", "manifest"] = "safetensors"
    tensors: int = Field(default=0, ge=0)


class MutationRecord(_GenomeModel):
    mutation_id: str
    kind: str
    reason: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    cost: dict[str, float] = Field(default_factory=dict)
    result: str = "pending"
    reverted: bool = False
    created_at: str = Field(default_factory=utc_now)


class EvaluationRecord(_GenomeModel):
    evaluation_id: str
    dataset_id: str
    dataset_version: str
    split: Literal["train", "validation", "test", "shadow"] = "validation"
    metrics: dict[str, float] = Field(default_factory=dict)
    passed: bool = False
    notes: list[str] = Field(default_factory=list)
    created_at: str = Field(default_factory=utc_now)


class ExpertGenome(_GenomeModel):
    expert_id: str = Field(min_length=1)
    parent_ids: list[str] = Field(default_factory=list)
    generation: int = Field(default=0, ge=0)
    domain: str = "general"

    architecture: dict[str, Any] = Field(default_factory=dict)
    specialization: dict[str, Any] = Field(default_factory=dict)
    weights: list[ArtifactReference] = Field(default_factory=list)
    dataset_provenance: dict[str, Any] = Field(default_factory=dict)

    mutations: list[MutationRecord] = Field(default_factory=list)
    evaluation_history: list[EvaluationRecord] = Field(default_factory=list)
    activation_statistics: dict[str, float] = Field(default_factory=dict)
    routing_statistics: dict[str, float] = Field(default_factory=dict)
    computational_cost: dict[str, float] = Field(default_factory=dict)
    compatibility: dict[str, Any] = Field(default_factory=dict)

    lifecycle_state: GenomeState = GenomeState.CREATED
    state_history: list[dict[str, str]] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _check_lineage(self) -> ExpertGenome:
        if self.expert_id in self.parent_ids:
            raise ValueError("an expert cannot be its own parent")
        if self.parent_ids and self.generation == 0:
            raise ValueError("experts with parents must have generation >= 1")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExpertGenome:
        return cls.model_validate(data)

    def identity_fingerprint(self) -> str:
        import hashlib

        material = f"{self.expert_id}|{','.join(sorted(self.parent_ids))}|{self.generation}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def latest_evaluation(self) -> EvaluationRecord | None:
        return self.evaluation_history[-1] if self.evaluation_history else None
