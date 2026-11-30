"""Multi-seed protocol demonstration using the measured synthetic ablation.

This produces confidence intervals for a subset of variants.  It is explicitly
synthetic evidence, not a real-LLM benchmark.
"""

from __future__ import annotations

import json
import os

from benchmarks.datasets import get_versioned_dataset
from benchmarks.experiment_registry import ExperimentRegistry
from benchmarks.protocol import MultiSeedProtocol, ProtocolSpec, write_benchmark_report
from experiments.ablation_study import _eval_rows, _run_variant


def run(output: str = "results/protocol_demo.json", seeds: list[int] | None = None) -> dict:
    seeds = seeds or [42, 43, 44]
    general = get_versioned_dataset("general", n_per_domain=500, seed=42)
    specialized = get_versioned_dataset("specialized", n_per_domain=500, seed=42)
    general_rows = _eval_rows(general, "test", 8)
    specialized_rows = _eval_rows(specialized, "test", 8)
    spec = ProtocolSpec(
        name="dmoE-3.0-synthetic-multiseed",
        model_id="synthetic://MockMoEModel",
        model_mode="synthetic",
        dataset_ids=[general.name, specialized.name],
        dataset_versions=[general.version, specialized.version],
        variants=["1_Baseline_Static", "3_Baseline_Dynamic_Expert", "6_Full_D_MoE"],
        seeds=seeds,
        metrics=["loss_specialized_after", "retention_pct", "specialization_gain"],
        validation_status="SYNTHETICALLY_VALIDATED",
        limitations=[
            "Synthetic MockMoEModel and synthetic data; no real LLM was evaluated.",
            "Three seeds only; intervals are normal approximations.",
            "CPU-only execution.",
        ],
    )
    registry = ExperimentRegistry("results/experiments.jsonl")

    def variant_fn(variant: str, seed: int) -> dict:
        result = _run_variant(variant, seed, general_rows, specialized_rows, general, specialized)
        return {
            "metrics": {
                "loss_specialized_after": result["metrics"]["loss_specialized_after"],
                "retention_pct": result["metrics"]["retention_pct"],
                "specialization_gain": result["metrics"]["specialization_gain"],
                "experts_count": result["metrics"]["experts_count"],
            },
            "metrics_source": "measured",
            "notes": {"variant": variant, "dataset_hash": general.content_hash},
        }

    run_result = MultiSeedProtocol(spec, registry).run(
        variant_fn,
        command="python -m experiments.protocol_demo",
        dataset_hashes={"general": general.content_hash, "specialized": specialized.content_hash},
    )
    report_path = write_benchmark_report(run_result, "results/BENCHMARK_REPORT.md")
    payload = run_result.to_dict()
    payload["report_path"] = report_path
    payload["validation_status"] = "SYNTHETICALLY_VALIDATED"
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps({key: payload[key] for key in ("protocol", "aggregates", "report_path")}, indent=2))
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/protocol_demo.json")
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    run(args.output, [42 + index for index in range(max(1, args.seeds))])
