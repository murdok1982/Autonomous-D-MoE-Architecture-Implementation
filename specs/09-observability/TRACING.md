# Tracing — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Nested spans, attributes, durations, snapshot.
- **Implementation:** `dynamic_moe_system/observability/telemetry.py` (`Span`, `Tracer`)
- **Verification:** `tests/unit/test_observability_dashboard.py::test_tracer_records_nested_spans`
- **Limitations:** In-process, bounded span buffer; no OpenTelemetry export or distributed context propagation.

---

## 1. API

`Tracer(max_spans=10000)`:

```python
with tracer.span("promotion", version_id="v2") as span:
    ...
    span.attributes["decision"] = "PASS"
```

- `span(name, **attributes)` returns a context manager.
- On exit, `status` is `OK` or `ERROR`, and `duration_ms` is recorded.
- `spans()` returns the buffer.
- `snapshot()` returns span records and counts.

## 2. Nesting

`Span` tracks parent/child via a stack on the tracer. Nested spans are recorded with `parent_id`. The test asserts a parent-child relationship.

## 3. Attributes

Attributes are JSON-serializable values. Common fields:

- `run_id`, `version_id`, `expert_id`;
- `operation`, `backend`;
- `status`, `error`.

Attributes are not automatically redacted; callers must avoid passing secrets.

## 4. Buffer

The tracer keeps at most `max_spans`; oldest spans are dropped. This is a ring-buffer-like cap, not a full trace store.

## 5. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| Exception in span | Status `ERROR`; exception propagates |
| Buffer full | Oldest dropped |
| Non-serializable attribute | Snapshot may stringify or fail |
| No active span | Span is a root |

## 6. Limitations

- No W3C traceparent or distributed context.
- No sampling policy.
- No exporter (OTLP/Jaeger/Zipkin).
- No span links or events.
- No async context propagation.
- Attributes can leak secrets if callers are careless.
- In-memory only.

## 7. Verification

```bash
pytest tests/unit/test_observability_dashboard.py::test_tracer_records_nested_spans -q
```
