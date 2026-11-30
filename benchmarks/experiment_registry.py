"""Immutable experiment records and an append-only registry."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from pydantic import BaseModel, Field, model_validator

from dynamic_moe_system.validation import ValidationStatus, status_from_string


class ExperimentRecord(BaseModel):
    experiment_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    model_id: str
    model_checkpoint: str | None = None
    dataset_id: str
    dataset_version: str
    seed: int
    hardware: dict[str, Any]
    configuration: dict[str, Any]
    metrics: dict[str, Any]
    execution_time_sec: float
    validation_status: str = ValidationStatus.NOT_TESTED.value
    limitations: list[str] = Field(default_factory=list)
    metrics_source: str = "measured"
    status: str = "completed"
    code_version: str = "unknown"
    notes: str | None = None

    @model_validator(mode="after")
    def _validate(self) -> ExperimentRecord:
        status_from_string(self.validation_status)
        if self.metrics_source != "measured":
            raise ValueError("Only measured metrics may be stored as experiment results.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.execution_time_sec < 0:
            raise ValueError("execution_time_sec must be non-negative")
        return self

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()


class ExperimentRegistry:
    """Append-only JSONL registry with atomic batch persistence."""

    def __init__(self, path: str) -> None:
        self.path = os.path.abspath(path)
        self._lock_path = self.path + ".lock"
        self._thread_lock = threading.RLock()
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if not os.path.exists(self.path):
            with open(self.path, "w", encoding="utf-8"):
                pass

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self._thread_lock:
            os.makedirs(os.path.dirname(self._lock_path), exist_ok=True)
            with open(self._lock_path, "a+", encoding="utf-8") as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)

    def _read(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        return records

    def add(self, record: ExperimentRecord) -> None:
        with self._locked():
            existing = {item.get("experiment_id") for item in self._read()}
            if record.experiment_id in existing:
                raise ValueError(f"Experiment {record.experiment_id} already registered; metrics are immutable.")
            payload = json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n"
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())

    def add_many(self, records: list[ExperimentRecord]) -> int:
        with self._locked():
            existing = {item.get("experiment_id") for item in self._read()}
            for record in records:
                if record.experiment_id in existing:
                    raise ValueError(f"Experiment {record.experiment_id} already registered.")
            payload = "".join(
                json.dumps(record.to_dict(), ensure_ascii=False, sort_keys=True) + "\n" for record in records
            )
            directory = os.path.dirname(self.path)
            fd, temporary = tempfile.mkstemp(prefix=".registry-", suffix=".jsonl", dir=directory)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    for item in self._read():
                        handle.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, self.path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            return len(records)

    def all(self) -> list[dict[str, Any]]:
        return self._read()

    def get(self, experiment_id: str) -> dict[str, Any] | None:
        for item in self._read():
            if item.get("experiment_id") == experiment_id:
                return item
        return None
