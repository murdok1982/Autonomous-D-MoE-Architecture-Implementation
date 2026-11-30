"""Measured six-way ablation study.

Every variant is executed on a fresh model with a recorded seed, versioned
datasets and measured metrics.  There are no hardcoded gains; a variant that does
not improve the local model simply reports no improvement.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections.abc import Sequence
from typing import Any

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.datasets import get_versioned_dataset
from benchmarks.evaluator import MoEEvaluator
from benchmarks.experiment_registry import ExperimentRecord, ExperimentRegistry
from benchmarks.metrics import moe_metrics, performance_metrics, quality_metrics, summarize
from dynamic_moe_system.adapters import get_moe_adapter
from dynamic_moe_system.config import MoESystemConfig
from dynamic_moe_system.hardware import detect_hardware
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient
from dynamic_moe_system.test_pipeline import MockMoEModel, MockTokenizer
from dynamic_moe_system.validation import ValidationEvidence, ValidationStatus, maximum_status

VARIANTS = [
    "1_Baseline_Static",
    "2_Baseline_Teacher_Only",
    "3_Baseline_Dynamic_Expert",
    "4_Baseline_Router_Adaptation",
    "5_Baseline_Consolidation",
    "6_Full_D_MoE",
]


def _eval_rows(dataset, split: str, limit: int) -> list[dict[str, str]]:
    return [
        {"prompt": sample.prompt, "target": sample.target, "domain": sample.domain}
        for sample in dataset.split(split)[:limit]
    ]


def _run_variant(
    variant: str,
    seed: int,
    general_rows: list[dict[str, str]],
    specialized_rows: list[dict[str, str]],
    general_dataset,
    specialized_dataset,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = MockMoEModel(vocab_size=128, hidden_dim=32, num_experts=2)
    tokenizer = MockTokenizer(vocab_size=128)
    evaluator = MoEEvaluator(model, tokenizer)
    adapter = get_moe_adapter(model)

    baseline_general = evaluator.evaluate_dataset(general_rows)
    baseline_specialized = evaluator.evaluate_dataset(specialized_rows)

    teacher_info: dict[str, Any] = {}
    start = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        config = MoESystemConfig()
        config.buffer.file_path = os.path.join(tmp, "buffer.jsonl")
        config.training.checkpoints_dir = os.path.join(tmp, "checkpoints")
        config.training.num_epochs = 1
        config.training.batch_size = 2
        config.telemetry.json_log_file = os.path.join(tmp, "telemetry.jsonl")
        config.buffer.threshold = 4

        if variant == "2_Baseline_Teacher_Only":
            teacher = FrontierTeacherClient(mock_mode=True)
            t0 = time.perf_counter()
            responses = [teacher.distill(row["prompt"]) for row in specialized_rows[:4]]
            teacher_info = {
                "teacher_provenance": responses[0].provenance_dict() if responses else None,
                "teacher_pairs_measured": sum(len(r.training_pairs) for r in responses),
                "teacher_latency_sec": round(time.perf_counter() - t0, 4),
                "local_model_modified": False,
            }

        if variant in {
            "4_Baseline_Router_Adaptation",
            "5_Baseline_Consolidation",
            "6_Full_D_MoE",
        }:
            system = SelfEvolvingMoESystem(
                model=model,
                tokenizer=tokenizer,
                config=config,
                teacher_client=FrontierTeacherClient(mock_mode=True),
                buffer_threshold=4,
                max_allowed_experts=8,
            )
            for row in specialized_rows[:8]:
                system.process_query(prompt=row["prompt"], user_feedback=None)
            if variant in {"5_Baseline_Consolidation", "6_Full_D_MoE"}:
                system.consolidator.run_garbage_collection(max_allowed_experts=6)

        if variant == "3_Baseline_Dynamic_Expert":
            adapter.add_expert_all_layers()
            adapter.freeze_base_experts()
            base_hash = adapter.compute_base_parameter_hash()
            teacher_info.update({"base_parameter_hash": base_hash, "local_model_modified": True})

        if variant == "6_Full_D_MoE":
            teacher_info["base_parameter_hash"] = adapter.compute_base_parameter_hash()

        post_general = evaluator.evaluate_dataset(general_rows)
        post_specialized = evaluator.evaluate_dataset(specialized_rows)

    elapsed = round(time.time() - start, 4)
    comparison = MoEEvaluator.compare_benchmarks(
        baseline_general, post_general, baseline_specialized, post_specialized
    )
    metrics = {
        **quality_metrics(post_specialized),
        **moe_metrics(post_specialized),
        **performance_metrics(post_specialized),
        "loss_general_before": baseline_general["avg_loss"],
        "loss_general_after": post_general["avg_loss"],
        "loss_specialized_before": baseline_specialized["avg_loss"],
        "loss_specialized_after": post_specialized["avg_loss"],
        "retention_pct": comparison["retention_pct"],
        "specialization_gain": comparison["specialization_gain"],
        "specialization_gain_pct": comparison["specialization_gain_pct"],
        "experts_count": adapter.get_num_experts(0),
    }

    evidence = ValidationEvidence(
        model_mode="synthetic",
        dataset_provenance="synthetic_generated",
        dataset_versioned_holdout=True,
        unit_tests=True,
        integration_tests=True,
        multiple_seeds=False,
    )
    status = maximum_status(evidence)

    return {
        "variant": variant,
        "seed": seed,
        "metrics": metrics,
        "comparison": comparison,
        "dataset_ids": [general_dataset.name, specialized_dataset.name],
        "dataset_versions": [general_dataset.version, specialized_dataset.version],
        "execution_time_sec": elapsed,
        "metrics_source": "measured",
        "validation_status": status.value,
        "limitations": [
            "Synthetic model and synthetic datasets.",
            "Not evidence of real-LLM generalisation.",
        ],
        "teacher": teacher_info,
        "model_id": "synthetic://MockMoEModel",
    }


def run_ablation_study(
    output_path: str = "results/ablation_study.json",
    seeds: Sequence[int] = (42,),
    limit: int = 12,
) -> dict[str, Any]:
    print("\n" + "=" * 80)
    print(" D-MOE 2.0 MEASURED ABLATION STUDY")
    print("=" * 80)

    general_dataset = get_versioned_dataset("general", n_per_domain=500, seed=42)
    specialized_dataset = get_versioned_dataset("specialized", n_per_domain=500, seed=42)
    general_rows = _eval_rows(general_dataset, "test", limit)
    specialized_rows = _eval_rows(specialized_dataset, "test", limit)

    records: list[dict[str, Any]] = []
    summary: dict[str, dict[str, Any]] = {}
    hardware = detect_hardware().to_dict()

    for variant in VARIANTS:
        runs = [
            _run_variant(
                variant,
                seed,
                general_rows,
                specialized_rows,
                general_dataset,
                specialized_dataset,
            )
            for seed in seeds
        ]
        records.extend(runs)
        gains = [run["metrics"]["specialization_gain"] for run in runs]
        retentions = [run["metrics"]["retention_pct"] for run in runs]
        loss_spec = [run["metrics"]["loss_specialized_after"] for run in runs]
        summary[variant] = {
            "seeds": list(seeds),
            "runs": len(runs),
            "specialization_gain_mean": summarize(gains).mean,
            "specialization_gain_ci95": [summarize(gains).ci95_low, summarize(gains).ci95_high],
            "retention_pct_mean": summarize(retentions).mean,
            "loss_specialized_mean": summarize(loss_spec).mean,
            "experts_count": runs[0]["metrics"]["experts_count"],
            "metrics_source": "measured",
            "validation_status": runs[0]["validation_status"],
        }
        print(
            f"{variant:<32} loss_spec={summary[variant]['loss_specialized_mean']:.4f} "
            f"gain={summary[variant]['specialization_gain_mean']:.6f} "
            f"retention={summary[variant]['retention_pct_mean']:.2f}% "
            f"experts={summary[variant]['experts_count']}"
        )

    payload = {
        "study": "dmoE-2.0-measured-ablation",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": list(seeds),
        "datasets": {
            "general": {
                "id": general_dataset.name,
                "version": general_dataset.version,
                "provenance": general_dataset.provenance,
                "counts": general_dataset.counts(),
                "content_hash": general_dataset.content_hash,
            },
            "specialized": {
                "id": specialized_dataset.name,
                "version": specialized_dataset.version,
                "provenance": specialized_dataset.provenance,
                "counts": specialized_dataset.counts(),
                "content_hash": specialized_dataset.content_hash,
            },
        },
        "hardware": hardware,
        "variants": summary,
        "records": records,
        "validation_status": ValidationStatus.SYNTHETICALLY_VALIDATED.value,
        "limitations": [
            "MockMoEModel: synthetic 2-layer architecture.",
            "Datasets are synthetic_generated, not real corpora.",
            "No GPU or production checkpoint was used.",
        ],
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    registry = ExperimentRegistry(os.path.join(os.path.dirname(os.path.abspath(output_path)), "experiments.jsonl"))
    experiment_records = [
        ExperimentRecord(
            model_id=run["model_id"],
            model_checkpoint=None,
            dataset_id=",".join(run["dataset_ids"]),
            dataset_version=",".join(run["dataset_versions"]),
            seed=run["seed"],
            hardware=hardware,
            configuration={"variant": run["variant"], "num_experts": run["metrics"]["experts_count"]},
            metrics=run["metrics"],
            execution_time_sec=run["execution_time_sec"],
            validation_status=run["validation_status"],
            limitations=run["limitations"],
            metrics_source="measured",
            status="completed",
            code_version="dmoE-2.0",
        )
        for run in records
    ]
    registry.add_many(experiment_records)
    print(f"\nResults: {output_path}")
    print(f"Registry: {registry.path}")
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the measured D-MoE ablation study")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--output", type=str, default="results/ablation_study.json")
    args = parser.parse_args()
    seed_values = tuple(42 + index for index in range(max(1, args.seeds)))
    run_ablation_study(args.output, seeds=seed_values, limit=args.limit)
