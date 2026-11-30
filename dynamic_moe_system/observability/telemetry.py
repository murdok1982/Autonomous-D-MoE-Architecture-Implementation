"""In-process metrics registry with Prometheus text exposition and light tracing."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator


class MetricRegistry:
    def __init__(self, namespace: str = "dmoe", max_histogram_samples: int = 10_000) -> None:
        self.namespace = namespace
        self.max_histogram_samples = max(1, max_histogram_samples)
        self._dropped_samples = 0
        self._lock = threading.Lock()
        self._counters: dict[str, float] = defaultdict(float)
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = defaultdict(list)
        self._labels: dict[str, dict[str, str]] = {}

    def _key(self, name: str, labels: dict[str, str] | None) -> str:
        if not labels:
            return name
        def escape(value: str) -> str:
            return str(value).replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n")

        suffix = ",".join(f'{escape(k)}="{escape(v)}"' for k, v in sorted(labels.items()))
        return f"{name}{{{suffix}}}"

    def inc(self, name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> None:
        with self._lock:
            self._counters[self._key(name, labels)] += value

    def set(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        with self._lock:
            self._gauges[self._key(name, labels)] = float(value)

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        if not math.isfinite(value):
            return
        with self._lock:
            bucket = self._histograms[self._key(name, labels)]
            bucket.append(float(value))
            if len(bucket) > self.max_histogram_samples:
                drop = len(bucket) - self.max_histogram_samples
                del bucket[:drop]
                self._dropped_samples += drop

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            histograms = {}
            for key, values in self._histograms.items():
                if not values:
                    continue
                ordered = sorted(values)
                histograms[key] = {
                    "count": len(ordered),
                    "sum": round(sum(ordered), 6),
                    "min": round(ordered[0], 6),
                    "max": round(ordered[-1], 6),
                    "p50": round(_percentile(ordered, 50), 6),
                    "p95": round(_percentile(ordered, 95), 6),
                    "p99": round(_percentile(ordered, 99), 6),
                }
            return {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "histograms": histograms,
                "dropped_samples": self._dropped_samples,
            }

    def prometheus_text(self) -> str:
        data = self.snapshot()
        lines: list[str] = []
        for name, value in sorted(data["counters"].items()):
            metric = self._prefixed(name)
            lines.append(f"# TYPE {metric} counter")
            lines.append(f"{metric} {value}")
        for name, value in sorted(data["gauges"].items()):
            metric = self._prefixed(name)
            lines.append(f"# TYPE {metric} gauge")
            lines.append(f"{metric} {value}")
        for name, stats in sorted(data["histograms"].items()):
            metric = self._prefixed(name)
            lines.append(f"# TYPE {metric} summary")
            for suffix in ("count", "sum", "p50", "p95", "p99"):
                lines.append(f'{metric}{{quantile="{suffix}"}} {stats[suffix]}')
        return "\n".join(lines) + ("\n" if lines else "")

    def _prefixed(self, name: str) -> str:
        safe = name.replace("-", "_").replace(".", "_")
        return f"{self.namespace}_{safe}" if self.namespace else safe


def _percentile(ordered: list[float], percentile: float) -> float:
    if not ordered:
        return 0.0
    position = (len(ordered) - 1) * (percentile / 100.0)
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class StructuredLogger:
    """Minimal structured JSON logger with secret redaction."""

    def __init__(self, path: str | None = None, level: str = "INFO", max_records: int = 10_000) -> None:
        self.path = path
        self.level = level
        self.max_records = max(1, max_records)
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._dropped = 0

    def log(self, level: str, event: str, **fields: Any) -> dict[str, Any]:
        from dynamic_moe_system.security.paths import redact_mapping

        record = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "level": level,
            "event": event,
            "fields": redact_mapping(fields),
        }
        with self._lock:
            self._records.append(record)
            if len(self._records) > self.max_records:
                drop = len(self._records) - self.max_records
                del self._records[:drop]
                self._dropped += drop
            if self.path:
                import json
                import os

                os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        return record

    def info(self, event: str, **fields: Any) -> dict[str, Any]:
        return self.log("INFO", event, **fields)

    def error(self, event: str, **fields: Any) -> dict[str, Any]:
        return self.log("ERROR", event, **fields)

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._records)


@dataclass
class Span:
    name: str
    trace_id: str
    span_id: str
    parent_id: str | None
    started_at: float
    attributes: dict[str, Any] = field(default_factory=dict)
    ended_at: float | None = None
    status: str = "OK"

    @property
    def duration_ms(self) -> float | None:
        if self.ended_at is None:
            return None
        return round((self.ended_at - self.started_at) * 1000.0, 6)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "attributes": dict(self.attributes),
        }


class Tracer:
    def __init__(self, max_spans: int = 10000) -> None:
        import uuid

        self.trace_id = uuid.uuid4().hex
        self._spans: list[Span] = []
        self._stack: list[Span] = []
        self.max_spans = max_spans

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        import uuid

        parent = self._stack[-1] if self._stack else None
        span = Span(
            name=name,
            trace_id=self.trace_id,
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent.span_id if parent else None,
            started_at=time.perf_counter(),
            attributes=dict(attributes),
        )
        self._stack.append(span)
        try:
            yield span
        except Exception:
            span.status = "ERROR"
            raise
        finally:
            self._stack.pop()
            span.ended_at = time.perf_counter()
            self._spans.append(span)
            if len(self._spans) > self.max_spans:
                self._spans = self._spans[-self.max_spans :]

    def spans(self) -> list[Span]:
        return list(self._spans)

    def snapshot(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "spans": [span.to_dict() for span in self._spans],
        }
