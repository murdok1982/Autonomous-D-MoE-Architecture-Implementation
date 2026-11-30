"""System snapshot shared by the API, CLI and optional dashboard."""

from __future__ import annotations

import time
from dataclasses import asdict, is_dataclass
from typing import Any


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump(mode="json"))
    return str(value)


def build_system_snapshot(
    plane: Any | None = None,
    memory_manager: Any | None = None,
    genome_manager: Any | None = None,
    model_registry: Any | None = None,
    metrics: Any | None = None,
    events: Any | None = None,
    experiments: list[dict[str, Any]] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {
        "schema_version": 3,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime": {},
        "memory": {},
        "genome": {},
        "models": [],
        "metrics": {},
        "events": [],
        "experiments": experiments or [],
        "system": {},
    }
    if plane is not None:
        snapshot["runtime"] = _jsonable(plane.stats())
    if memory_manager is not None:
        snapshot["memory"] = _jsonable(memory_manager.metrics())
    if genome_manager is not None:
        snapshot["genome"] = _jsonable(genome_manager.to_snapshot())
    if model_registry is not None:
        models = model_registry.list()
        snapshot["models"] = [_jsonable(model) for model in models]
    if metrics is not None:
        snapshot["metrics"] = _jsonable(metrics.snapshot())
        snapshot["prometheus"] = metrics.prometheus_text()
    if events is not None:
        snapshot["events"] = [_jsonable(event) for event in events.history(limit=100)]
        if hasattr(events, "verify_chain"):
            ok, errors = events.verify_chain()
            snapshot["audit_chain"] = {"valid": ok, "errors": errors}
    if extra:
        snapshot["extra"] = _jsonable(extra)
    return _jsonable(snapshot)
