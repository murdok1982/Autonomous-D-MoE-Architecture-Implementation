"""Append-only, hash-chained audit event bus.

Every structural or lifecycle operation in D-MoE 3.0 publishes an immutable
event.  Events are chained with SHA-256 so silent deletion or reordering of the
audit log is detectable.  The bus is thread-safe and persists atomically.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EventType(str, Enum):
    EXPERT_CREATED = "expert.created"
    EXPERT_SPLIT = "expert.split"
    EXPERT_MUTATED = "expert.mutated"
    EXPERT_MERGED = "expert.merged"
    EXPERT_QUARANTINED = "expert.quarantined"
    EXPERT_PRUNED = "expert.pruned"
    EXPERT_RESTORED = "expert.restored"
    GENOME_REGISTERED = "genome.registered"
    GENOME_TRANSITION = "genome.transition"
    MODEL_CANDIDATE = "model.candidate"
    MODEL_PROMOTED = "model.promoted"
    MODEL_ROLLED_BACK = "model.rolled_back"
    SHADOW_COMPARISON = "model.shadow_comparison"
    POLICY_DECISION = "policy.decision"
    EXPERIMENT_RECORDED = "experiment.recorded"
    SECURITY_ALERT = "security.alert"
    AGENT_PROPOSAL = "agent.proposal"
    MEMORY_EVICTION = "memory.eviction"
    MEMORY_LOAD = "memory.load"
    TRAINING_STARTED = "training.started"
    TRAINING_FINISHED = "training.finished"


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass(frozen=True)
class Event:
    event_type: str
    actor: str
    payload: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: str = field(default_factory=_now)
    causation_id: str | None = None
    previous_hash: str = ""
    event_hash: str = ""

    def canonical(self) -> str:
        body = {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "actor": self.actor,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "causation_id": self.causation_id,
            "previous_hash": self.previous_hash,
        }
        return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)

    def compute_hash(self) -> str:
        return hashlib.sha256(self.canonical().encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "actor": self.actor,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "causation_id": self.causation_id,
            "previous_hash": self.previous_hash,
            "event_hash": self.event_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Event:
        return cls(
            event_type=data["event_type"],
            actor=data["actor"],
            payload=data.get("payload", {}),
            event_id=data.get("event_id", uuid.uuid4().hex),
            timestamp=data.get("timestamp", _now()),
            causation_id=data.get("causation_id"),
            previous_hash=data.get("previous_hash", ""),
            event_hash=data.get("event_hash", ""),
        )


class EventBus:
    """Thread-safe event bus with optional JSONL audit persistence."""

    def __init__(
        self,
        path: str | None = None,
        max_events: int = 100_000,
        anchor_secret: str | None = None,
    ) -> None:
        self.path = os.path.abspath(path) if path else None
        self.anchor_secret = anchor_secret or os.getenv("DMOE_AUDIT_ANCHOR_KEY")
        self.anchor_path = f"{self.path}.anchor" if self.path else None
        self.max_events = max(1, max_events)
        self._events: list[Event] = []
        self._subscribers: list[Callable[[Event], None]] = []
        self._lock = threading.RLock()
        self._last_hash = ""
        self._dropped = 0
        if self.path and os.path.exists(self.path):
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                event = Event.from_dict(json.loads(line))
                self._events.append(event)
                self._last_hash = event.event_hash

    def subscribe(self, callback: Callable[[Event], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(callback)

        def unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return unsubscribe

    def publish(
        self,
        event_type: EventType | str,
        actor: str,
        payload: dict[str, Any] | None = None,
        causation_id: str | None = None,
    ) -> Event:
        with self._lock:
            event = Event(
                event_type=event_type.value if isinstance(event_type, EventType) else str(event_type),
                actor=actor,
                payload=payload or {},
                causation_id=causation_id,
                previous_hash=self._last_hash,
            )
            event = Event(
                event_type=event.event_type,
                actor=event.actor,
                payload=event.payload,
                event_id=event.event_id,
                timestamp=event.timestamp,
                causation_id=event.causation_id,
                previous_hash=event.previous_hash,
                event_hash=event.compute_hash(),
            )
            self._events.append(event)
            self._last_hash = event.event_hash
            if len(self._events) > self.max_events:
                overflow = len(self._events) - self.max_events
                del self._events[:overflow]
                self._dropped += overflow
            if self.path:
                os.makedirs(os.path.dirname(self.path), exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(event.to_dict(), sort_keys=True, default=str) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                self._write_anchor()
            subscribers = list(self._subscribers)
        for callback in subscribers:
            callback(event)
        return event

    def history(self, event_type: EventType | str | None = None, limit: int | None = None) -> list[Event]:
        with self._lock:
            events = list(self._events)
        if event_type is not None:
            value = event_type.value if isinstance(event_type, EventType) else str(event_type)
            events = [event for event in events if event.event_type == value]
        if limit is not None:
            events = events[-limit:]
        return events

    def _write_anchor(self) -> None:
        if not self.anchor_path:
            return
        payload = {
            "schema_version": 1,
            "count": len(self._events),
            "dropped": self._dropped,
            "first_hash": self._events[0].event_hash if self._events else "",
            "head_hash": self._last_hash,
            "updated_at": _now(),
        }
        if self.anchor_secret:
            material = json.dumps(
                {key: value for key, value in payload.items() if key != "hmac"},
                sort_keys=True,
                separators=(",", ":"),
            )
            payload["hmac"] = hmac.new(
                self.anchor_secret.encode("utf-8"), material.encode("utf-8"), hashlib.sha256
            ).hexdigest()
        temporary = self.anchor_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.anchor_path)

    def verify_chain(self) -> tuple[bool, list[str]]:
        """Recompute hashes, links and the local head/count anchor.

        The anchor detects tail truncation or last-event replacement.  It is
        local, not an external notary; an attacker able to rewrite both log and
        anchor is out of scope and must be addressed with external anchoring.
        """
        errors: list[str] = []
        with self._lock:
            events = list(self._events)
            anchor = None
            if self.anchor_path and os.path.exists(self.anchor_path):
                try:
                    with open(self.anchor_path, encoding="utf-8") as handle:
                        anchor = json.load(handle)
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"anchor unreadable: {exc}")
        previous = events[0].previous_hash if events else ""
        for index, event in enumerate(events):
            if event.previous_hash != previous:
                errors.append(f"event {index} previous_hash mismatch")
            recomputed = event.compute_hash()
            if event.event_hash != recomputed:
                errors.append(f"event {index} hash mismatch")
            previous = event.event_hash
        if anchor is not None:
            if int(anchor.get("count", -1)) != len(events):
                errors.append("anchor count mismatch (log truncated or extended)")
            if anchor.get("head_hash") != (events[-1].event_hash if events else ""):
                errors.append("anchor head mismatch")
            if events and anchor.get("first_hash") not in {events[0].event_hash, events[0].previous_hash}:
                errors.append("anchor first hash mismatch")
            if self.anchor_secret:
                material = json.dumps(
                    {key: value for key, value in anchor.items() if key != "hmac"},
                    sort_keys=True,
                    separators=(",", ":"),
                )
                expected = hmac.new(
                    self.anchor_secret.encode("utf-8"), material.encode("utf-8"), hashlib.sha256
                ).hexdigest()
                if not hmac.compare_digest(expected, str(anchor.get("hmac", ""))):
                    errors.append("anchor HMAC mismatch")
        return (not errors, errors)

    def __iter__(self) -> Iterator[Event]:
        return iter(self.history())

    def __len__(self) -> int:
        with self._lock:
            return len(self._events)
