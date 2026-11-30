# Scientific Validation — D-MoE 3.0

## 1. Validation levels

| Level | Definition | Current evidence |
| :--- | :--- | :--- |
| Unit | Isolated component passes tests | 169-pass suite (+2 skipped CUDA tests) includes unit modules |
| Integration | Cross-module behavior passes | Trainer, runtime, distributed smoke |
| Synthetic | Random/tiny model + synthetic data | Protocol demo, zero-downtime demo, ablation |
| Real model | Pre-trained checkpoint loaded/fingerprinted | **Not evaluated** (no checkpoint available/authorized) |
| Benchmark | Real model + held-out data + ≥3 seeds + CI | **Not reached** |
| Production | Human review + operations + security sign-off | **Not claimed** |

## 2. What was measured

Environment: Python 3.12.16, PyTorch 2.15.0+cpu, Transformers 5.24.1, Pydantic 2.14.4, Linux, CPU only.

### 2.1 Multi-seed protocol

Source: `results/protocol_demo.json`, `results/BENCHMARK_REPORT.md`.
Model: `MockMoEModel` (2 MoE layers, hidden 32, random init). Data: synthetic versioned `general`/`specialized`, 8 test rows. Seeds: 42, 43, 44.

| Variant | Specialized loss mean ± std | Retention % | Specialization gain | Experts |
| :--- | ---: | ---: | ---: | ---: |
| Baseline static | 5.003791 ± 0.082341 | 100.000 ± 0.000 | 0.000000 ± 0.000000 | 2 |
| Dynamic expert | 5.004219 ± 0.082951 | 99.983 ± 0.029 | -0.000428 ± 0.002734 | 3 |
| Full D-MoE | 5.004873 ± 0.083341 | 99.957 ± 0.075 | -0.001081 ± 0.006129 | 6 |

95% CI (normal approximation):
- Dynamic gain: [-0.003521, 0.002666]
- Full gain: [-0.008017, 0.005854]

**Conclusion:** no specialization improvement; the CI includes zero and the point estimate is slightly negative. Adding experts did not help this tiny random model.

### 2.2 Zero-downtime demo

Source: `results/zero_downtime_demo.json`.

- Baseline loss: 4.990909
- Candidate before training: 4.990909
- Candidate after 12 AdamW steps: 1.790374
- Requests served during training: over 100 (157 in the recorded run)
- Active fingerprint unchanged: true
- Promotion policy: PASS (relaxed demo policy: no test/manifest evidence required)
- Rollback: succeeded
- Validation: `SYNTHETICALLY_VALIDATED`

This measures concurrency and isolation, not model quality.

### 2.3 Distributed smoke

2 processes, gloo: all-reduce of `[1,2]` produced 3.0 on both ranks; all-gather saw both ranks. This validates process-group plumbing only.

## 3. What was not measured

- Real pre-trained MoE perplexity or downstream accuracy.
- GPU throughput, VRAM, CUDA graphs or `torch.compile`.
- Live vLLM inference or Expert Parallelism.
- Multi-node training/inference.
- Human evaluation.
- Energy consumption.
- Statistical t-tests beyond normal-approximation CIs.

No number in reports is derived from a simulation unless explicitly labelled `SIMULATED`/`ESTIMATED`.

## 4. Protocol for real-model validation

1. Obtain a local pre-trained MoE checkpoint (no automatic download).
2. Load with `ModelMode.REAL`; verify provenance/fingerprint.
3. Build disjoint train/validation/test splits with content hashes.
4. Freeze a protocol spec (`ProtocolSpec`, `model_mode="real_model"`).
5. Run ≥3 seeds for each variant; record hardware and code version.
6. Report mean, std, 95% CI and paired deltas.
7. Preserve negative results.
8. Do not claim `BENCHMARK_VALIDATED` until `ValidationEvidence` supports it.

## 5. Ablations

Implemented switches:

| Technique | Switch | Default |
| :--- | :--- | :--- |
| EWC | `continual.enable_ewc` | true |
| Replay | `continual.enable_replay` | true |
| Distillation | `continual.enable_distillation` | true |
| LwF | `continual.enable_lwf` | false |
| Gradient projection (diagonal) | `continual.enable_gradient_projection` | false |
| Routing strategy | `routing.strategy` | adaptive |
| Consolidation method | `FunctionalConsolidation(strategy=...)` | functional |

Only measured ablations should be published. Current protocol demo covers static vs dynamic vs full, not every switch.

## 6. Reproducibility

- Seeds recorded in every experiment.
- Dataset content hashes and versions recorded.
- Hardware, Python, torch and code commit recorded.
- Artifact hashes available for genomes/manifests.
- Registry is append-only; duplicate experiment IDs rejected.
- Normal-approximation CI is documented as such.

## 7. Scientific status

`SYNTHETICALLY_VALIDATED` for the recorded evidence. No real-model improvement is claimed. Negative results are retained by design.
