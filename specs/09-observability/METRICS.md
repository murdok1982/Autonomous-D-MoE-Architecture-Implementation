# Metrics — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** Counters, gauges, histograms, snapshots, Prometheus text.
- **Implementation:** `dynamic_moe_system/observability/telemetry.py` (`MetricRegistry`)
- **Verification:** `tests/unit/test_observability_dashboard.py::test_metrics_registry_prometheus_and_percentiles`
- **Limitations:** In-process only; no exporter, scrape config, retention or alerting.

---

## 1. API

`MetricRegistry(namespace="dmoe")`:

| Method | Behavior |
| :--- | :--- |
| `inc(name, value=1.0, labels=None)` | Counter |
| `set(name, value, labels=None)` | Gauge |
| `observe(name, value, labels=None)` | Histogram sample |
| `snapshot()` | Nested dict of all metrics |
| `prometheus_text()` | Prometheus text exposition |

Labels are converted into stable keys. The namespace prefixes exported metric names.

## 2. Histograms

Histogram samples retain an ordered list; `snapshot()` and Prometheus output expose:

- count;
- sum;
- min/max;
- p50/p95/p99 via nearest-rank percentile.

`_percentile()` is simple and dependency-free. With very few samples, percentiles are coarse.

## 3. Prometheus Text

`prometheus_text()` emits `# HELP`/`# TYPE` lines and label sets. It is compatible with a basic Prometheus text scrape but is not validated by a Prometheus server.

## 4. Instrumentation Points

| Plane | Example metrics |
| :--- | :--- |
| Inference | promotions, rollbacks, rejected promotions, shadow comparisons, leases |
| Memory | loads, evictions, pressure, rejections |
| Evolution | operations, rewards, quarantine counts |
| Training | loss, tokens, validation status |
| Security | secret findings, manifest failures |
| Observability | dashboard requests |

Not every point is instrumented; the registry is a toolkit, not an auto-instrumentation layer.

## 5. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| Unknown metric name | Created on first use |
| No samples | Percentiles omitted/zero |
| Non-numeric value | Python error |
| High-cardinality labels | Memory growth (no guard) |

## 6. Limitations

- No persistence; metrics vanish on restart.
- No aggregation across processes.
- No cardinality limits.
- No timers/context helpers beyond `observe`.
- No exemplars or native histograms.
- No alert rules.
- Prometheus endpoint does not authenticate.
- No measured production metrics.

## 7. Verification

```bash
pytest tests/unit/test_observability_dashboard.py::test_metrics_registry_prometheus_and_percentiles -q
```
