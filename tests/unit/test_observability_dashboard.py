"""Observability snapshot, metrics exposition, tracing and dashboard API."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from dynamic_moe_system.dashboard import DashboardServer
from dynamic_moe_system.observability import MetricRegistry, StructuredLogger, Tracer, build_system_snapshot


def test_metrics_registry_prometheus_and_percentiles():
    registry = MetricRegistry(namespace="dmoe")
    for value in (1.0, 2.0, 3.0, 4.0):
        registry.observe("latency_ms", value)
    registry.inc("promotions")
    registry.set("active_experts", 3)
    snapshot = registry.snapshot()
    assert snapshot["counters"]["promotions"] == 1
    assert snapshot["histograms"]["latency_ms"]["p95"] == 3.85
    text = registry.prometheus_text()
    assert "dmoe_promotions 1.0" in text
    assert "dmoe_active_experts 3.0" in text


def test_structured_logger_redacts_secrets():
    logger = StructuredLogger()
    record = logger.info("teacher_call", api_key="sk-SECRET1234567890", note="ok")
    assert "sk-SECRET" not in json.dumps(record)
    assert "REDACTED" in json.dumps(record)


def test_tracer_records_nested_spans():
    tracer = Tracer()
    with tracer.span("outer", stage="test"):
        with tracer.span("inner"):
            pass
    spans = tracer.spans()
    assert [span.name for span in spans] == ["inner", "outer"]
    assert spans[1].duration_ms is not None


def test_snapshot_contains_required_sections():
    metrics = MetricRegistry()
    metrics.set("active_experts", 2)
    snapshot = build_system_snapshot(metrics=metrics, experiments=[{"experiment_id": "x"}])
    for key in ("schema_version", "runtime", "memory", "genome", "models", "metrics", "events", "experiments"):
        assert key in snapshot
    assert snapshot["metrics"]["gauges"]["active_experts"] == 2


def test_dashboard_refuses_non_loopback_without_explicit_opt_in():
    import pytest

    from dynamic_moe_system.dashboard import DashboardServer

    with pytest.raises(ValueError):
        DashboardServer(lambda: {}, host="0.0.0.0", port=0)
    server = DashboardServer(lambda: {}, host="127.0.0.1", port=0).start(background=True)
    try:
        assert server.port > 0
    finally:
        server.stop()


def test_audit_chain_detects_tail_truncation(tmp_path):
    from dynamic_moe_system.core.events import EventBus, EventType

    log = tmp_path / "events.jsonl"
    bus = EventBus(str(log))
    for index in range(3):
        bus.publish(EventType.TRAINING_STARTED, actor="test", payload={"i": index})
    assert bus.verify_chain()[0]
    # Truncate the last line while leaving the anchor intact.
    lines = log.read_text(encoding="utf-8").splitlines()
    log.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    reloaded = EventBus(str(log))
    ok, errors = reloaded.verify_chain()
    assert not ok
    assert any("anchor" in error for error in errors)


def test_dashboard_serves_ui_api_and_security_headers():
    snapshot = {"schema_version": 3, "generated_at": "now", "experiments": []}
    server = DashboardServer(lambda: snapshot, port=0).start(background=True)
    try:
        base = f"http://127.0.0.1:{server.port}"
        with urllib.request.urlopen(f"{base}/api/snapshot", timeout=5) as response:
            payload = json.loads(response.read().decode())
            assert payload["schema_version"] == 3
            assert response.headers["X-Content-Type-Options"] == "nosniff"
            assert "default-src 'self'" in response.headers["Content-Security-Policy"]
        with urllib.request.urlopen(f"{base}/", timeout=5) as response:
            html = response.read().decode()
            assert "Evolution Console" in html
        with urllib.request.urlopen(f"{base}/app.js", timeout=5) as response:
            assert "api/snapshot" in response.read().decode()
        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as response:
            assert json.loads(response.read())["status"] == "ok"
        try:
            urllib.request.urlopen(f"{base}/api/unknown", timeout=5)
            raise AssertionError("expected 404")
        except urllib.error.HTTPError as error:
            assert error.code == 404
    finally:
        server.stop()
