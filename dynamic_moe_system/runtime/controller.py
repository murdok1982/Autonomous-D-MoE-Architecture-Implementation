"""Control-plane controller: train candidates in isolation, shadow, promote, rollback."""

from __future__ import annotations

import copy
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from dynamic_moe_system.core.events import EventBus, EventType
from dynamic_moe_system.core.policies import GateResult, GateStatus, PromotionEvidence, PromotionPolicy
from dynamic_moe_system.runtime.inference import InferencePlane, PromotionRejected, ShadowResult
from dynamic_moe_system.runtime.versions import ModelVersion


class CandidateMemoryError(RuntimeError):
    """Raised when a candidate cannot fit the configured memory budget."""


class TrainingStatus(str, Enum):
    IDLE = "IDLE"
    RUNNING = "RUNNING"
    SUCCEEDED = "SUCCEEDED"
    FAILED = "FAILED"
    PROMOTED = "PROMOTED"
    REJECTED = "REJECTED"


@dataclass
class CandidateJob:
    job_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    version_id: str | None = None
    status: TrainingStatus = TrainingStatus.IDLE
    started_at: float | None = None
    finished_at: float | None = None
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    decision: GateResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "version_id": self.version_id,
            "status": self.status.value,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "result": dict(self.result),
            "error": self.error,
            "decision": None if self.decision is None else self.decision.to_dict(),
        }


class ZeroDowntimeController:
    """Process-local control plane.

    - Training always runs on a deep-copied candidate.
    - The active model is never mutated.
    - Promotion is a single pointer swap guarded by policy evidence.
    - Rollback restores the previous retained version.
    """

    def __init__(
        self,
        plane: InferencePlane,
        policy: PromotionPolicy | None = None,
        events: EventBus | None = None,
        max_candidate_bytes: int | None = None,
    ) -> None:
        self.plane = plane
        self.policy = policy or PromotionPolicy()
        self.events = events
        self.max_candidate_bytes = max_candidate_bytes
        self._job: CandidateJob | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()

    def create_candidate(self, metadata: dict[str, Any] | None = None) -> ModelVersion:
        active = self.plane.current()
        if active is None:
            raise RuntimeError("No active model version to clone")
        estimated_bytes = sum(
            parameter.numel() * parameter.element_size() for parameter in active.model.parameters()
        )
        if self.max_candidate_bytes is not None and estimated_bytes > self.max_candidate_bytes:
            raise CandidateMemoryError(
                f"Candidate requires ~{estimated_bytes} bytes, budget is {self.max_candidate_bytes}"
            )
        candidate_model = copy.deepcopy(active.model)
        candidate_model.eval()
        return self.plane.register_candidate(
            candidate_model,
            metadata={"origin": "control_plane_clone", **(metadata or {})},
        )

    def train_candidate(
        self,
        train_fn: Callable[[Any], dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> CandidateJob:
        with self._lock:
            if self._job is not None and self._job.status is TrainingStatus.RUNNING:
                raise RuntimeError("A candidate training job is already running")
            version = self.create_candidate(metadata)
            job = CandidateJob(version_id=version.version_id, status=TrainingStatus.RUNNING, started_at=time.time())
            self._job = job
        if self.events is not None:
            self.events.publish(
                EventType.TRAINING_STARTED,
                actor="control_plane",
                payload={"job_id": job.job_id, "version_id": job.version_id},
            )

        def run() -> None:
            self.plane.mark_training(version.version_id, True)
            try:
                result = train_fn(version.model) or {}
                self.plane.refresh_fingerprint(version.version_id)
                with self._lock:
                    job.result = dict(result)
                    job.status = TrainingStatus.SUCCEEDED
                    job.finished_at = time.time()
                if self.events is not None:
                    self.events.publish(
                        EventType.TRAINING_FINISHED,
                        actor="control_plane",
                        payload={"job_id": job.job_id, "status": job.status.value, "result": job.result},
                    )
            except Exception as exc:  # noqa: BLE001 - job must record failure
                with self._lock:
                    job.status = TrainingStatus.FAILED
                    job.error = str(exc)
                    job.finished_at = time.time()
                try:
                    self.plane.archive(version.version_id)
                except Exception:  # noqa: BLE001
                    pass
            finally:
                self.plane.mark_training(version.version_id, False)

        self._thread = threading.Thread(target=run, daemon=True, name="dmoe-candidate-training")
        self._thread.start()
        return job

    def wait(self, timeout: float | None = None) -> CandidateJob:
        if self._thread is not None:
            self._thread.join(timeout=timeout)
        with self._lock:
            if self._job is None:
                raise RuntimeError("No candidate job")
            return self._job

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {} if self._job is None else self._job.to_dict()

    def shadow(
        self,
        operation: Callable[[Any], Any],
        agreement: Callable[[Any, Any], float] | None = None,
    ) -> ShadowResult[Any]:
        with self._lock:
            if self._job is None or self._job.version_id is None:
                raise RuntimeError("No candidate to shadow")
            version_id = self._job.version_id
        return self.plane.shadow(version_id, operation, agreement=agreement)

    def evaluate_and_promote(
        self,
        evidence: PromotionEvidence,
        force: bool = False,
        reason: str = "",
    ) -> GateResult:
        decision = self.policy.evaluate(evidence)
        with self._lock:
            if self._job is None or self._job.version_id is None:
                raise RuntimeError("No candidate to promote")
            job = self._job
        assert job.version_id is not None
        if decision.status is not GateStatus.PASS and not force:
            job.status = TrainingStatus.REJECTED
            job.decision = decision
            self.plane.record_evaluation(job.version_id, {"promotion_rejected": 1.0})
            if self.events is not None:
                self.events.publish(
                    EventType.POLICY_DECISION,
                    actor="control_plane",
                    payload={"version_id": job.version_id, "decision": decision.to_dict()},
                )
            return decision
        try:
            self.plane.promote(job.version_id, decision=decision, force=force, reason=reason)
        except PromotionRejected as exc:
            job.status = TrainingStatus.REJECTED
            job.error = str(exc)
            return GateResult("promotion", GateStatus.FAIL, str(exc))
        job.status = TrainingStatus.PROMOTED
        job.decision = decision
        if self.events is not None:
            self.events.publish(
                EventType.POLICY_DECISION,
                actor="control_plane",
                payload={"version_id": job.version_id, "decision": decision.to_dict()},
            )
        return decision

    def rollback(self, reason: str = "") -> ModelVersion:
        return self.plane.rollback(reason=reason)
