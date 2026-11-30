"""Inference plane with atomic version promotion and request leases.

Guarantees (torch/Python backend):
- The active model object is never modified in place by this plane.
- A promotion swaps one immutable reference under a lock; in-flight requests
  keep a lease on the version they started with and finish against it.
- A candidate cannot replace the active version without an accepted policy
  decision (unless the caller explicitly uses ``force=True`` for experiments).
- Rollback restores the previous active version if it is still retained.
- Draining is cooperative: once leases reach zero the retired version is
  archived, never deleted while leased.

These guarantees are process-local.  ``torch.compile``, CUDA graphs and vLLM
have different constraints; see ``runtime/backends.py``.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from dynamic_moe_system.core.events import EventBus, EventType
from dynamic_moe_system.core.policies import GateResult, GateStatus, PolicyDecision
from dynamic_moe_system.runtime.versions import ModelVersion, VersionState, model_fingerprint, new_version

T = TypeVar("T")


class InferencePlaneError(RuntimeError):
    pass


class PromotionRejected(InferencePlaneError):
    pass


class VersionNotFound(InferencePlaneError):
    pass


@dataclass
class ShadowResult(Generic[T]):
    candidate_version: str
    active_version: str
    candidate_output: T
    active_output: T
    agreement: float | None
    candidate_latency_ms: float
    active_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_version": self.candidate_version,
            "active_version": self.active_version,
            "agreement": self.agreement,
            "candidate_latency_ms": self.candidate_latency_ms,
            "active_latency_ms": self.active_latency_ms,
        }


@dataclass
class PlaneStats:
    active_version: str | None = None
    versions: dict[str, dict[str, Any]] = field(default_factory=dict)
    promotions: int = 0
    rollbacks: int = 0
    rejected_promotions: int = 0
    shadow_comparisons: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version,
            "versions": dict(self.versions),
            "promotions": self.promotions,
            "rollbacks": self.rollbacks,
            "rejected_promotions": self.rejected_promotions,
            "shadow_comparisons": self.shadow_comparisons,
        }


class _Lease(AbstractContextManager[ModelVersion]):
    def __init__(self, plane: InferencePlane, version: ModelVersion) -> None:
        self.plane = plane
        self.version = version
        self._released = False

    def __enter__(self) -> ModelVersion:
        return self.version

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.plane._release(self.version)
        self._released = True


class InferencePlane:
    def __init__(
        self,
        initial_model: Any | None = None,
        events: EventBus | None = None,
        max_retained_versions: int = 3,
        drain_timeout_seconds: float = 30.0,
    ) -> None:
        self._lock = threading.RLock()
        self._condition = threading.Condition(self._lock)
        self._versions: dict[str, ModelVersion] = {}
        self._active_id: str | None = None
        self._previous_active_id: str | None = None
        self._promotions = 0
        self._rollbacks = 0
        self._rejected = 0
        self._shadow_comparisons = 0
        self.max_retained_versions = max(1, max_retained_versions)
        self.drain_timeout_seconds = drain_timeout_seconds
        self.events = events
        self._training_candidates: set[str] = set()
        if initial_model is not None:
            version = new_version(initial_model, metadata={"origin": "initial"})
            version.state = VersionState.ACTIVE
            self._versions[version.version_id] = version
            self._active_id = version.version_id

    # Registration ---------------------------------------------------------
    def register_candidate(
        self,
        model: Any,
        metadata: dict[str, Any] | None = None,
        fingerprint: str | None = None,
    ) -> ModelVersion:
        version = new_version(model, metadata=metadata, fingerprint=fingerprint)
        with self._condition:
            self._versions[version.version_id] = version
            self._condition.notify_all()
        if self.events is not None:
            self.events.publish(
                EventType.MODEL_CANDIDATE,
                actor="inference_plane",
                payload={"version_id": version.version_id, "fingerprint": version.fingerprint},
            )
        return version

    def get(self, version_id: str) -> ModelVersion:
        with self._lock:
            try:
                return self._versions[version_id]
            except KeyError as exc:
                raise VersionNotFound(version_id) from exc

    def current(self) -> ModelVersion | None:
        with self._lock:
            if self._active_id is None:
                return None
            return self._versions[self._active_id]

    def mark_training(self, version_id: str, training: bool = True) -> None:
        with self._condition:
            if training:
                self._training_candidates.add(version_id)
            else:
                self._training_candidates.discard(version_id)
            self._condition.notify_all()

    def refresh_fingerprint(self, version_id: str) -> str:
        """Recompute a candidate fingerprint after its isolated training run."""
        version = self.get(version_id)
        fingerprint = model_fingerprint(version.model)
        with self._lock:
            version.fingerprint = fingerprint
            version.metadata["fingerprint_refreshed_at"] = time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
            )
        return fingerprint

    # Leases & execution ---------------------------------------------------
    def acquire(self, version_id: str | None = None) -> _Lease:
        with self._condition:
            target = version_id or self._active_id
            if target is None:
                raise InferencePlaneError("No active model version")
            version = self._versions.get(target)
            if version is None:
                raise VersionNotFound(str(target))
            # New requests must never acquire a retired version, even if other
            # in-flight requests still hold leases on it.
            if version.state in {VersionState.ARCHIVED, VersionState.ROLLED_BACK}:
                raise InferencePlaneError(f"Version {target} is not serviceable ({version.state.value})")
            version.leases += 1
            version.total_requests += 1
            return _Lease(self, version)

    def _release(self, version: ModelVersion) -> None:
        with self._condition:
            version.leases = max(0, version.leases - 1)
            if version.leases == 0 and version.state in {VersionState.DRAINING, VersionState.ROLLED_BACK}:
                version.state = VersionState.ARCHIVED
                self._prune_archived()
            self._condition.notify_all()

    def execute(self, operation: Callable[[Any], T], version_id: str | None = None) -> T:
        with self.acquire(version_id) as version:
            return operation(version.model)

    def drain(self, timeout: float | None = None) -> bool:
        """Wait until no non-active version holds a lease."""
        deadline = time.monotonic() + (self.drain_timeout_seconds if timeout is None else timeout)
        with self._condition:
            while True:
                busy = any(
                    version.leases > 0 and version.version_id != self._active_id
                    for version in self._versions.values()
                )
                if not busy:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._condition.wait(timeout=min(remaining, 0.1))

    # Promotion / rollback -------------------------------------------------
    def promote(
        self,
        version_id: str,
        decision: GateResult | PolicyDecision | None = None,
        force: bool = False,
        reason: str = "",
    ) -> ModelVersion:
        candidate = self.get(version_id)
        if candidate.state in {VersionState.ACTIVE, VersionState.ARCHIVED, VersionState.ROLLED_BACK}:
            raise PromotionRejected(f"Cannot promote version in state {candidate.state.value}")
        if decision is not None and not force:
            status = decision.status if isinstance(decision, GateResult) else decision.decision
            if status is not GateStatus.PASS:
                self._rejected += 1
                raise PromotionRejected(f"Promotion policy rejected candidate: {decision}")
        current_fingerprint = model_fingerprint(candidate.model)
        if current_fingerprint != candidate.fingerprint:
            raise PromotionRejected(
                "Candidate weights changed after fingerprint registration; "
                "call refresh_fingerprint() before promotion"
            )
        with self._condition:
            old_id = self._active_id
            if old_id is not None and old_id != version_id:
                old = self._versions[old_id]
                old.state = VersionState.DRAINING
                self._previous_active_id = old_id
            candidate.state = VersionState.ACTIVE
            self._active_id = version_id
            self._promotions += 1
            self._condition.notify_all()
        if self.events is not None:
            self.events.publish(
                EventType.MODEL_PROMOTED,
                actor="inference_plane",
                payload={
                    "version_id": version_id,
                    "previous_version": old_id,
                    "fingerprint": candidate.fingerprint,
                    "reason": reason,
                },
            )
        return candidate

    def rollback(self, reason: str = "") -> ModelVersion:
        with self._condition:
            target_id = self._previous_active_id
            if target_id is None or target_id not in self._versions:
                raise InferencePlaneError("No previous active version retained for rollback")
            current_id = self._active_id
            if current_id is not None and current_id != target_id:
                current = self._versions[current_id]
                if current.leases == 0:
                    current.state = VersionState.ROLLED_BACK
                else:
                    current.state = VersionState.ROLLED_BACK
            self._active_id = target_id
            self._versions[target_id].state = VersionState.ACTIVE
            self._previous_active_id = current_id
            self._rollbacks += 1
            self._condition.notify_all()
            target = self._versions[target_id]
        if self.events is not None:
            self.events.publish(
                EventType.MODEL_ROLLED_BACK,
                actor="inference_plane",
                payload={"version_id": target.version_id, "reason": reason},
            )
        return target

    def archive(self, version_id: str) -> None:
        with self._condition:
            version = self._versions[version_id]
            if version.leases > 0:
                raise InferencePlaneError("Cannot archive a version with active leases")
            if version.version_id == self._active_id:
                raise InferencePlaneError("Cannot archive the active version")
            version.state = VersionState.ARCHIVED
            self._condition.notify_all()

    def _prune_archived(self) -> None:
        archived = [
            (version.created_at, version.version_id)
            for version in self._versions.values()
            if version.state is VersionState.ARCHIVED and version.leases == 0
        ]
        archived.sort()
        while len(archived) > self.max_retained_versions:
            _, version_id = archived.pop(0)
            self._versions.pop(version_id, None)

    def promote_with_gate(
        self,
        version_id: str,
        decision: GateResult | PolicyDecision | None,
        force: bool = False,
        reason: str = "",
    ) -> bool:
        try:
            self.promote(version_id, decision=decision, force=force, reason=reason)
            return True
        except PromotionRejected:
            return False

    # Shadow mode ----------------------------------------------------------
    def shadow(
        self,
        candidate_version_id: str,
        operation: Callable[[Any], T],
        agreement: Callable[[T, T], float] | None = None,
    ) -> ShadowResult[T]:
        """Run the same operation against candidate and active versions."""
        active = self.current()
        if active is None:
            raise InferencePlaneError("No active version for shadow comparison")
        candidate = self.get(candidate_version_id)
        if candidate.state is VersionState.ACTIVE:
            raise InferencePlaneError("Shadow candidate is already active")

        started = time.perf_counter()
        with self.acquire(active.version_id) as active_version:
            active_output = operation(active_version.model)
        active_ms = (time.perf_counter() - started) * 1000.0

        started = time.perf_counter()
        with self.acquire(candidate.version_id) as candidate_version:
            candidate_output = operation(candidate_version.model)
        candidate_ms = (time.perf_counter() - started) * 1000.0

        agreement_value = agreement(active_output, candidate_output) if agreement else None
        with self._condition:
            candidate.shadow_samples += 1
            self._shadow_comparisons += 1
            if agreement_value is not None:
                previous = candidate.shadow_agreement
                count = candidate.shadow_samples
                candidate.shadow_agreement = (
                    agreement_value if previous is None else previous + (agreement_value - previous) / count
                )
            self._condition.notify_all()
        result = ShadowResult(
            candidate_version=candidate.version_id,
            active_version=active.version_id,
            candidate_output=candidate_output,
            active_output=active_output,
            agreement=agreement_value,
            candidate_latency_ms=candidate_ms,
            active_latency_ms=active_ms,
        )
        if self.events is not None:
            self.events.publish(
                EventType.SHADOW_COMPARISON,
                actor="inference_plane",
                payload=result.to_dict(),
            )
        return result

    def record_evaluation(self, version_id: str, metrics: dict[str, float]) -> None:
        version = self.get(version_id)
        with self._lock:
            version.evaluation.update(metrics)

    # Introspection --------------------------------------------------------
    def stats(self) -> PlaneStats:
        with self._lock:
            return PlaneStats(
                active_version=self._active_id,
                versions={version_id: version.to_dict() for version_id, version in self._versions.items()},
                promotions=self._promotions,
                rollbacks=self._rollbacks,
                rejected_promotions=self._rejected,
                shadow_comparisons=self._shadow_comparisons,
            )

    def versions(self) -> list[ModelVersion]:
        with self._lock:
            return list(self._versions.values())

    def verify_active_integrity(self) -> bool:
        with self._lock:
            if self._active_id is None:
                return False
            version = self._versions[self._active_id]
            return model_fingerprint(version.model) == version.fingerprint

    @contextmanager
    def training_window(self, version_id: str) -> Iterator[None]:
        """Mark a candidate as training; inference is never blocked by it."""
        self.mark_training(version_id, True)
        try:
            yield
        finally:
            self.mark_training(version_id, False)
