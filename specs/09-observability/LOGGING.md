# Logging — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Structured records, redaction, levels, sinks.
- **Implementation:** `dynamic_moe_system/observability/telemetry.py` (`StructuredLogger`), `security/paths.py` (`redact_secrets`, `redact_mapping`)
- **Verification:** `tests/unit/test_observability_dashboard.py::test_structured_logger_redacts_secrets`
- **Limitations:** In-memory/file sink only; no rotation, shipping or centralized aggregation.

---

## 1. Record Format

`StructuredLogger.log(level, event, **fields)` returns a dict:

```json
{
  "timestamp": "2026-11-30T...Z",
  "level": "INFO",
  "event": "promotion",
  "fields": {"version_id": "v-...", "decision": "PASS"}
}
```

Records are appended in memory and optionally written as JSONL to a file.

## 2. Redaction

`redact_secrets(text)` replaces common patterns:

- `sk-...` API keys;
- bearer tokens;
- password/secret assignments;
- long hex/base64-like values in key contexts.

`redact_mapping(payload)` recursively redacts dictionary values.

**Test:** a secret passed to the logger is absent from the stored record.

## 3. Levels

`DEBUG`, `INFO`, `WARNING`, `ERROR`. The logger filters below the configured level.

## 4. Sinks

- In-memory list (`records()`);
- optional file path, appended one JSON object per line.

No syslog, stdout JSON mode, rotation or compression.

## 5. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| File unwritable | Exception |
| Non-serializable field | `default=str` where supported; otherwise error |
| Secret in nested list | `redact_mapping` may miss non-dict structures |
| High volume | Unbounded memory if file-only sink not used |

## 6. Limitations

- Redaction is pattern-based and can miss novel secret formats.
- No log rotation or retention.
- No correlation ID standard beyond `run_id` conventions.
- No PII classification.
- No centralized collector.
- File writes are not fsync'd.
- Not tested for multi-process concurrent writes.

## 7. Verification

```bash
pytest tests/unit/test_observability_dashboard.py::test_structured_logger_redacts_secrets -q
```
