# Expert Routing — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED` on synthetic logits
- **Scope:** Routing strategies, health monitoring, fallback and comparison.
- **Implementation:** `dynamic_moe_system/routing/strategies.py`, `routing/__init__.py`
- **Verification:** `pytest tests/unit/test_routing_strategies.py -q`
- **Limitations:** No production traffic calibration; no learned router policy; no real-model routing benchmark.

---

## 1. Contract

`BaseStrategy.route(logits, context) -> RoutingDecision` where:

- `logits`: `[tokens, experts]`;
- `decision.indices`: selected expert indices;
- `decision.weights`: normalized weights summing to 1;
- `decision.metrics`: entropy, max probability, load, etc.;
- `decision.strategy`: strategy name.

All strategies must return valid indices on the correct device and normalized weights.

## 2. Strategies

| Strategy | Selection |
| :--- | :--- |
| `TopKStrategy` | Highest `k` logits |
| `ConfidenceAwareStrategy` | Adaptive `k` based on max probability and threshold |
| `LoadAwareStrategy` | Penalizes saturated experts using runtime load |
| `HierarchicalStrategy` | Selects group then expert within group |
| `DomainAwareStrategy` | Adds a per-domain affinity vector |
| `MultiObjectiveStrategy` | Weighted quality, latency, cost, uncertainty, imbalance |

`MultiObjectiveStrategy` can exclude unavailable experts using `ExpertRuntimeStats`.

## 3. Dynamic Top-K

The adaptive router computes `k` from probability mass/entropy within configured bounds (`top_k`, `max_top_k`). This is a heuristic, not a learned policy.

## 4. Health Monitoring

`RoutingHealthMonitor`:

- records selected indices;
- computes utilization and entropy;
- reports `collapsed`, `saturated`, `underutilized`;
- provides `fallback_route()` when health is unacceptable.

Fallback is deterministic (top-k) and does not attempt to repair the router.

## 5. Comparison

`RoutingPolicyComparator.compare(logits)` runs every strategy on the same logits and returns per-strategy decisions and metrics. This supports offline comparison, not online A/B testing.

## 6. Configuration

`RoutingConfig` controls `top_k`, `max_top_k`, dynamic top-k, thresholds, load-balance strength and multi-objective weights. Weights are defaults, not calibrated constants.

## 7. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| `top_k > max_top_k` | Config validation error |
| Fewer experts than `k` | Strategy clamps to available experts |
| All logits equal | Uniform-ish weights; entropy high |
| Monitor collapse | Fallback route |
| Unknown strategy name | `build_strategy` raises |

## 8. Limitations

- No router training or calibration on real data.
- `DomainAwareStrategy` requires an affinity matrix supplied by the caller.
- `LoadAwareStrategy` depends on caller-provided stats; stale stats degrade decisions.
- No expert-parallel communication cost model.
- Health thresholds are defaults, not tuned.

## 9. Verification

```bash
pytest tests/unit/test_routing_strategies.py -q
```

Observed tests: normalized routes for all strategies, load-aware saturation penalty, multi-objective exclusion, health fallback, comparator coverage.
