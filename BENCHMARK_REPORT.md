# Benchmark Report — D-MoE 3.0

**Status:** `SYNTHETICALLY_VALIDATED` · **Hardware:** CPU only · **Model:** `synthetic://MockMoEModel` · **Data:** synthetic versioned · **Seeds:** 42, 43, 44

> This report contains **measured synthetic** results. It is not evidence of real-LLM quality or a production improvement. No GPU, real checkpoint, or vLLM engine was available.

## 1. Protocol

- Harness: `benchmarks.protocol.MultiSeedProtocol`
- Script: `python -m experiments.protocol_demo --seeds 3`
- Artifacts: `results/protocol_demo.json`, `results/experiments.jsonl`, `results/BENCHMARK_REPORT.md`
- Rows per variant: 8 held-out test rows from synthetic `general`/`specialized` datasets
- Model: 2-layer `MockMoEModel`, hidden 32, random initialization
- Metrics: token-weighted specialized loss, retention, specialization gain, expert count
- CI: normal approximation, documented as approximate

## 2. Results

| Variant | Specialized loss | Retention | Gain | Experts |
| :--- | ---: | ---: | ---: | ---: |
| 1 Baseline static | 5.003791 ± 0.082341 | 100.000% | 0.000000 ± 0.000000 | 2 |
| 3 Dynamic expert | 5.004219 ± 0.082951 | 99.983% | -0.000428 ± 0.002734 | 3 |
| 6 Full D-MoE | 5.004873 ± 0.083341 | 99.957% | -0.001081 ± 0.006129 | 6 |

### 95% CI

- Dynamic gain: `[-0.003521, 0.002666]`
- Full D-MoE gain: `[-0.008017, 0.005854]`

## 3. Interpretation

- All variants are statistically indistinguishable on this tiny random model.
- Adding experts did not reduce specialized loss; the full variant is slightly worse in point estimate.
- Retention remained high because base experts are frozen, not because a real model retained knowledge.
- This validates wiring, leakage controls, measurement and reporting—not model quality.

## 4. Zero-downtime demo (separate measurement)

| Metric | Value |
| :--- | ---: |
| Baseline loss | 4.990909 |
| Candidate after training | 1.790374 |
| Requests served during training | 142 |
| Active fingerprint unchanged | true |
| Promotion | PASS (relaxed demo policy) |
| Rollback | succeeded |

Source: `results/zero_downtime_demo.json`.

## 5. Reproducibility

| Item | Value |
| :--- | :--- |
| Python | 3.12.16 |
| PyTorch | 2.15.0+cpu |
| Transformers | 5.24.1 |
| Pydantic | 2.14.4 |
| Code version | see `results/protocol_demo.json` (git commit at run time) |
| Test suite | 169 passed + 2 skipped (CUDA-gated) |

## 6. Missing evidence

- Real pre-trained MoE checkpoint (perplexity/accuracy/F1).
- GPU latency/throughput/VRAM.
- Live vLLM Expert Parallelism.
- Multi-node scaling.
- Human evaluation.
- Full ablation of every continual-learning switch.

## 7. Claim policy

Maximum honest status: `SYNTHETICALLY_VALIDATED`. Do not upgrade without the evidence in `dynamic_moe_system/validation.py` and `SCIENTIFIC_VALIDATION.md`.
