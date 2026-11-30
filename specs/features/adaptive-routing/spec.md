# Feature Spec: Adaptive Routing

## Problem
Routing used a fixed top-k and a threshold gate without calibration, entropy monitoring or policy comparison. Collapse toward one expert was not measured.

## Expected Behavior
- Dynamic top-k derived from routing entropy, clamped to `max_top_k`.
- Calibration reduces logit sharpness when one expert dominates, without changing argmax order.
- Report entropy, confidence, load imbalance and utilization.
- Compare `top_k`, `dynamic_top_k` and `calibrated` policies on identical logits.
- Confidence gate still masks an unproven new expert.

## Inputs / Outputs
Input: router logits `[tokens, experts]`. Output: selected weights/indices, `k`, metrics.

## Interfaces
`AdaptiveRouter.route`, `RoutingEvaluator.compare`, `apply_confidence_gate`, `compute_router_metrics`.

## Constraints
- No hardcoded assumption of an expert count.
- Calibration must not change the ranking.
- Metrics must be finite and utilization bounded.

## Edge Cases
One expert, uniform logits, fully collapsed logits, empty batch, k > experts.

## Acceptance Criteria
- **AC-20:** calibrated entropy is higher than raw under collapse, confidence lower.
- **AC-21:** dynamic k is 1 for peaked routing and max for uniform routing.
- **AC-22:** all policies report bounded metrics.

## Tests
`tests/unit/test_adaptive_routing.py`, `tests/test_router_calibration.py`.

## Risks
Calibration is a diagnostic/safety mechanism, not proof of domain specialization; specialization requires measured per-domain loss.
