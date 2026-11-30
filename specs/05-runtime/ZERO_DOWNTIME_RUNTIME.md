# Zero-Downtime Runtime — D-MoE 3.0

- **Status:** `SYNTHETICALLY_VALIDATED` (process-local, CPU)
- **Scope:** Serving while training, version promotion, rollback, drain, shadow.
- **Implementation:** `runtime/inference.py`, `runtime/controller.py`, `runtime/versions.py`
- **Verification:** `pytest tests/integration/test_zero_downtime_runtime.py -q`; `python -m experiments.zero_downtime_demo`
- **Limitations:** No real model, GPU, multi-process or production traffic.

---

## 1. Problem

In-place training blocks inference and risks serving partially updated weights. Killing and restarting a process drops requests. D-MoE explores a third path: keep the active version immutable, train a separate candidate, and switch a pointer only after policy approval.

## 2. Guarantees

| Guarantee | Mechanism | Evidence |
| :--- | :--- | :--- |
| In-flight requests keep old weights | Per-version leases | Integration test |
| Active weights are not mutated by training | Candidate deep-copy + fingerprint | Integration test |
| Promotion is policy-gated | `PromotionPolicy` | Integration test |
| Failed promotion leaves active unchanged | State check before swap | Integration test |
| Rollback restores previous version | `_previous_active_id` | Demo + test |
| Old version not archived while leased | Lease check | Code + test |
| Training does not hold a global inference lock | Separate candidate thread | Demo |

## 3. Sequence

```mermaid
sequenceDiagram
    participant T as Trainer thread
    participant C as Controller
    participant P as InferencePlane
    participant S as Serving threads
    participant G as Policy

    S->>P: acquire v1
    T->>C: train_candidate(fn)
    C->>P: register v2 CANDIDATE
    loop training
        S->>P: acquire v1
        P-->>S: v1 lease
    end
    T-->>C: metrics
    C->>G: evaluate evidence
    G-->>C: PASS
    C->>P: promote(v2, decision)
    P->>P: fingerprint check + swap
    P-->>S: new requests use v2
    Note over S,P: existing v1 leases drain
```

## 4. Controller API

`ZeroDowntimeController`:

| Method | Behavior |
| :--- | :--- |
| `create_candidate(metadata)` | Deep-copy active model, register version |
| `train_candidate(fn, metadata)` | Start background training job |
| `wait(timeout)` | Wait for job completion |
| `status()` | Job state and metrics |
| `shadow(operation, agreement)` | Compare candidate and active |
| `evaluate_and_promote(evidence)` | Policy + promotion |
| `rollback(reason)` | Restore previous active |

## 5. Measured Demo

Source: `results/zero_downtime_demo.json`.

- baseline loss: 4.990909
- candidate loss before: 4.990909
- candidate after: 1.790374
- requests served during training: 142
- active fingerprint unchanged: true
- promotion: PASS
- rollback: OK
- model: `synthetic://MockMoEModel`
- status: `SYNTHETICALLY_VALIDATED`

The loss drop demonstrates the candidate learned the tiny synthetic batch. It is **not** evidence of real-model improvement or generalization.

## 6. Policy Relaxation in the Demo

The demo uses:

```python
PromotionPolicy(
    require_tests=False,
    require_manifest=False,
    require_signature=False,  # demo-only relaxed policy
    require_holdout_dataset=True,
    require_shadow=False,
)
```

The holdout is a synthetic dataset id. Therefore the `PASS` is a mechanics check, not a production approval.

## 7. Failure Behavior

| Failure | Result |
| :--- | :--- |
| Candidate training exception | Job `FAILED`; active unchanged |
| Policy FAIL | `PromotionRejected`; active unchanged |
| Fingerprint mismatch | `PromotionRejected` |
| No previous version on rollback | `InferencePlaneError` |
| Drain timeout | `False` |
| Archive leased version | Raises |

## 8. Limitations

- **Process-local:** multiple worker processes would each need their own plane or a coordinator.
- **No persistence:** active pointer is lost on restart.
- **No backpressure:** a flood of requests can starve candidate training.
- **No KV-cache preservation:** each version owns its cache.
- **No GPU:** CUDA graphs, VRAM and real model execution are unvalidated.
- **No production traffic:** 142 synthetic requests is a correctness signal.
- **Memory growth:** old versions remain until leases drain.

## 9. Verification

```bash
pytest tests/integration/test_zero_downtime_runtime.py -q
python -m experiments.zero_downtime_demo
```
