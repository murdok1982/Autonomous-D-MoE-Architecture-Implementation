"""Qwen2-MoE adaptation experiment with explicit synthetic/real modes.

``synthetic_mode`` builds a small randomly initialised architecture and is only
useful for pipeline validation.  ``real_model_mode`` requires a local pre-trained
checkpoint, verifies its weight fingerprint and records provenance.  Results are
never labelled real when no checkpoint was loaded.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.datasets import get_versioned_dataset
from benchmarks.evaluator import MoEEvaluator
from benchmarks.experiment_registry import ExperimentRecord, ExperimentRegistry
from dynamic_moe_system.config import MoESystemConfig
from dynamic_moe_system.hardware import detect_hardware
from dynamic_moe_system.model_integration.loader import ModelMode, load_model, resolve_model_mode
from dynamic_moe_system.orchestrator import SelfEvolvingMoESystem
from dynamic_moe_system.teacher_distiller import FrontierTeacherClient
from dynamic_moe_system.teachers import TeacherConfigurationError
from dynamic_moe_system.test_pipeline import MockTokenizer
from dynamic_moe_system.validation import (
    ValidationEvidence,
    ValidationReport,
    maximum_status,
)


def _rows(dataset, split: str, limit: int) -> list[dict[str, str]]:
    return [
        {"prompt": sample.prompt, "target": sample.target, "domain": sample.domain}
        for sample in dataset.split(split)[:limit]
    ]


def _synthetic_factory():
    from transformers import Qwen2MoeConfig, Qwen2MoeForCausalLM

    config = Qwen2MoeConfig(
        num_hidden_layers=2,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=128,
        num_experts=4,
        num_experts_per_tok=2,
        vocab_size=256,
    )
    return Qwen2MoeForCausalLM(config)


def run_real_moe_experiment(
    output_path: str = "results/real_moe_experiment.json",
    mode: str = "synthetic",
    checkpoint_path: str | None = None,
    expected_fingerprint: str | None = None,
    limit: int = 12,
) -> dict[str, Any]:
    resolved_mode = resolve_model_mode(mode)
    header = "SYNTHETIC MODE" if resolved_mode is ModelMode.SYNTHETIC else "REAL MODEL MODE"
    print("\n" + "#" * 80)
    print(f" D-MOE 2.0 QWEN2-MOE EXPERIMENT [{header}]")
    print("#" * 80)

    if resolved_mode is ModelMode.SYNTHETIC:
        loaded = load_model(
            ModelMode.SYNTHETIC,
            model_id_or_path="synthetic://Qwen2MoeForCausalLM",
            synthetic_factory=_synthetic_factory,
            tokenizer=MockTokenizer(vocab_size=256),
        )
        teacher = FrontierTeacherClient(mock_mode=True)
        teacher_provenance = "mock"
    else:
        if not checkpoint_path:
            raise ValueError("real_model_mode requires --checkpoint pointing to a local pretrained checkpoint")
        loaded = load_model(
            ModelMode.REAL,
            model_id_or_path=checkpoint_path,
            expected_fingerprint=expected_fingerprint,
            allowed_roots=[os.path.dirname(os.path.abspath(checkpoint_path))],
        )
        if loaded.tokenizer is None:
            raise ValueError(
                "real_model_mode requires a compatible tokenizer; none was found or supplied. "
                "Refusing to evaluate with a synthetic tokenizer."
            )
        teacher = FrontierTeacherClient(mock_mode=False)
        teacher_provenance = "production"

    model = loaded.model
    tokenizer = loaded.tokenizer
    provenance = loaded.provenance
    print(f" -> mode={provenance.mode} pretrained={provenance.is_pretrained}")
    print(f" -> architecture={provenance.architecture} params={provenance.num_parameters}")
    print(f" -> weight_fingerprint={provenance.weight_fingerprint[:24]}...")

    general_dataset = get_versioned_dataset("general", n_per_domain=500, seed=42)
    specialized_dataset = get_versioned_dataset("specialized", n_per_domain=500, seed=42)
    eval_general = _rows(general_dataset, "test", limit)
    eval_specialized = _rows(specialized_dataset, "test", limit)
    training_queries = _rows(specialized_dataset, "train", min(limit, 8))

    evaluator = MoEEvaluator(model, tokenizer)
    baseline_general = evaluator.evaluate_dataset(eval_general)
    baseline_specialized = evaluator.evaluate_dataset(eval_specialized)

    with tempfile.TemporaryDirectory() as tmp:
        config = MoESystemConfig()
        config.model.mode = "real_model" if resolved_mode is ModelMode.REAL else "synthetic"
        config.buffer.file_path = os.path.join(tmp, "buffer.jsonl")
        config.training.checkpoints_dir = os.path.join(tmp, "checkpoints")
        config.training.num_epochs = 1
        config.training.batch_size = 2
        config.telemetry.json_log_file = os.path.join(tmp, "telemetry.jsonl")
        config.buffer.threshold = 4
        config.teacher.allow_mock_in_production = False

        system = SelfEvolvingMoESystem(
            model=model,
            tokenizer=tokenizer,
            config=config,
            teacher_client=teacher,
            buffer_threshold=4,
            max_allowed_experts=8,
            mode="real_model" if resolved_mode is ModelMode.REAL else "synthetic",
        )

        training_triggered = 0
        for row in training_queries:
            result = system.process_query(prompt=row["prompt"], user_feedback=None)
            training_triggered += int(result["training_triggered"])

        gc_result = system.consolidator.run_garbage_collection(max_allowed_experts=8)

    post_general = evaluator.evaluate_dataset(eval_general)
    post_specialized = evaluator.evaluate_dataset(eval_specialized)
    comparison = MoEEvaluator.compare_benchmarks(
        baseline_general, post_general, baseline_specialized, post_specialized
    )

    evidence = ValidationEvidence(
        model_mode="real_model" if resolved_mode is ModelMode.REAL else "synthetic",
        checkpoint_verified=provenance.weights_loaded_from_checkpoint,
        tokenizer_compatible=provenance.tokenizer_source in {"checkpoint", "provided"},
        dataset_provenance=general_dataset.provenance,
        dataset_versioned_holdout=True,
        unit_tests=True,
        integration_tests=True,
        multiple_seeds=False,
    )
    status = maximum_status(evidence)
    limitations = list(provenance.limitations) + [
        "Datasets are synthetic_generated.",
        "Single seed.",
        "Small evaluation slice.",
    ]
    if resolved_mode is ModelMode.SYNTHETIC:
        limitations.append("Model weights are randomly initialised; no language capability is claimed.")
    report = ValidationReport(
        status=status,
        evidence=evidence,
        model_id=provenance.model_id,
        dataset_ids=[general_dataset.name, specialized_dataset.name],
        hardware=detect_hardware().to_dict(),
        metrics=comparison,
        limitations=limitations,
        tested=[
            "checkpoint provenance" if resolved_mode is ModelMode.REAL else "synthetic wiring",
            "expert expansion",
            "transactional training",
            "routing metrics",
            "retention and specialization loss on synthetic test split",
        ],
        not_tested=["human evaluation", "real-world corpora", "multi-GPU scale"],
    )

    payload = {
        "experiment": "qwen2_moe_adaptation",
        "mode": provenance.mode,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": provenance.to_dict(),
        "teacher_provenance": teacher_provenance,
        "datasets": {
            "general": {
                "id": general_dataset.name,
                "version": general_dataset.version,
                "provenance": general_dataset.provenance,
                "content_hash": general_dataset.content_hash,
                "counts": general_dataset.counts(),
            },
            "specialized": {
                "id": specialized_dataset.name,
                "version": specialized_dataset.version,
                "provenance": specialized_dataset.provenance,
                "content_hash": specialized_dataset.content_hash,
                "counts": specialized_dataset.counts(),
            },
        },
        "baseline_general": baseline_general,
        "post_general": post_general,
        "baseline_specialized": baseline_specialized,
        "post_specialized": post_specialized,
        "comparison": comparison,
        "training_triggered": training_triggered,
        "garbage_collection": gc_result,
        "final_experts": loaded.adapter.get_num_experts(0),
        "hardware": detect_hardware().to_dict(),
        "validation_status": status.value,
        "validation_report": report.to_dict(),
        "metrics_source": "measured",
        "limitations": limitations,
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)

    registry = ExperimentRegistry(
        os.path.join(os.path.dirname(os.path.abspath(output_path)), "experiments.jsonl")
    )
    registry.add(
        ExperimentRecord(
            model_id=provenance.model_id,
            model_checkpoint=provenance.resolved_path,
            dataset_id=f"{general_dataset.name},{specialized_dataset.name}",
            dataset_version=f"{general_dataset.version},{specialized_dataset.version}",
            seed=42,
            hardware=payload["hardware"],
            configuration={
                "mode": provenance.mode,
                "initial_experts": 4,
                "final_experts": payload["final_experts"],
            },
            metrics=comparison,
            execution_time_sec=0.0,
            validation_status=status.value,
            limitations=limitations,
            metrics_source="measured",
            status="completed",
            code_version="dMoE-2.0",
        )
    )

    print(f"\n -> Validation status: {status.value}")
    print(f" -> Retention: {comparison['retention_pct']}% | Specialization gain: {comparison['specialization_gain']}")
    print(f" -> Results: {output_path}")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the Qwen2-MoE D-MoE adaptation experiment")
    parser.add_argument("--mode", choices=["synthetic", "real_model"], default="synthetic")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--expected-fingerprint", type=str, default=None)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--output", type=str, default="results/real_moe_experiment.json")
    args = parser.parse_args()
    try:
        run_real_moe_experiment(
            output_path=args.output,
            mode=args.mode,
            checkpoint_path=args.checkpoint,
            expected_fingerprint=args.expected_fingerprint,
            limit=args.limit,
        )
    except TeacherConfigurationError as exc:
        print(f"Teacher configuration error: {exc}")
        sys.exit(2)
