# vLLM Integration — D-MoE 3.0

- **Status:** `IMPLEMENTED` (optional control plane) / `BLOCKED` (live execution)
- **Scope:** Probe, engine lifecycle, promotion, generation delegation, capability reporting.
- **Implementation:** `dynamic_moe_system/runtime/vllm_adapter.py`, `runtime/backends.py`
- **Verification:** `tests/unit/test_backends_security.py::test_vllm_adapter_never_fakes_an_engine`
- **Limitations:** vLLM is not installed in the reference environment; no live engine, no throughput or latency data.

---

## 1. Position

D-MoE does **not** patch vLLM internals and does **not** claim in-place weight updates. It treats vLLM as an external serving engine and acts as a control plane:

- probe availability;
- build a new engine for a new model version;
- swap the engine reference;
- shut down the old engine;
- delegate generation.

## 2. API

`VLLMStatus`:

- `installed: bool`
- `version: str | None`
- `capabilities: BackendCapabilities`
- `limitations: list[str]`

`VLLMControlPlane`:

| Method | Behavior |
| :--- | :--- |
| `probe_vllm()` | Import and report version or unavailable |
| `require_available()` | Raise `VLLMUnavailable` if missing |
| `build_engine(path, **kwargs)` | Call provided factory |
| `promote(path, **kwargs)` | Build new, swap, shutdown old |
| `generate(prompts, **kwargs)` | Delegate |
| `describe()` | Status |

## 3. No Fake Engine

If vLLM is missing or no factory is provided, every operation raises. The adapter never returns a dummy object, a mock engine or a silently degraded path. This is tested.

## 4. Capability Position

`BackendCapabilities` for `vllm` declares:

- atomic pointer swap: true;
- in-flight leases: true;
- in-place weight update: false;
- KV cache preserved: false;
- expert parallel: true (engine-dependent);
- distributed: true (engine-dependent);
- `tested_here: false`.

The booleans describe intended control-plane semantics, not verified live behavior. The notes explicitly say no live engine was available.

## 5. Integration Pattern

```python
control = VLLMControlPlane(engine_factory=my_factory)
control.build_engine("/models/v1")
control.generate(["hello"])
control.promote("/models/v2")   # builds v2, shuts down v1
```

The caller owns engine lifecycle and health checks. D-MoE does not manage vLLM's scheduler, KV cache or tensor parallelism.

## 6. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| vLLM not installed | `VLLMUnavailable` on build/generate |
| No engine factory | `VLLMUnavailable` |
| Engine construction fails | Exception propagates; old engine retained |
| Old engine lacks `shutdown` | Skipped gracefully |
| Generate before build | `VLLMUnavailable` |

## 7. What Would Be Required for a Live Claim

1. Install a pinned vLLM version.
2. Build an engine from a real checkpoint.
3. Measure load time, latency and throughput.
4. Verify version replacement behavior.
5. Verify expert-parallel support for the chosen model.
6. Confirm KV-cache and request-drain semantics.
7. Record hardware, version and limitations.

None of these were performed.

## 8. Limitations

- No live vLLM execution.
- No real checkpoint.
- No performance data.
- No GPU.
- Version-specific behavior unknown.
- The adapter does not implement request draining across engines; the caller must handle in-flight requests.
- No authentication or multi-tenant isolation.

## 9. Verification

```bash
pytest tests/unit/test_backends_security.py::test_vllm_adapter_never_fakes_an_engine -q
```
