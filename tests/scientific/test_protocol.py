"""Reproducible multi-seed protocol, aggregates and honest reports."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from benchmarks.experiment_registry import ExperimentRegistry
from benchmarks.protocol import (
    MultiSeedProtocol,
    ProtocolError,
    ProtocolSpec,
    write_benchmark_report,
)


def test_protocol_records_seeds_and_reports_confidence_intervals(tmp_path):
    registry = ExperimentRegistry(str(tmp_path / "experiments.jsonl"))
    spec = ProtocolSpec(
        name="ablation",
        model_id="synthetic://tiny",
        model_mode="synthetic",
        variants=["baseline", "dynamic"],
        seeds=[1, 2, 3],
        metrics=["loss"],
        validation_status="SYNTHETICALLY_VALIDATED",
        limitations=["tiny random model"],
    )

    def variant_fn(variant: str, seed: int):
        loss = 1.0 if variant == "baseline" else 1.0 - 0.01 * seed
        return {"metrics": {"loss": loss}, "metrics_source": "measured"}

    run = MultiSeedProtocol(spec, registry).run(variant_fn, command="pytest")
    assert len(run.records) == 6
    assert {"baseline", "dynamic"} <= set(run.aggregates)
    summary = run.aggregates["dynamic"]["loss"]
    assert summary.n == 3
    assert summary.ci95_low <= summary.mean <= summary.ci95_high
    report = write_benchmark_report(run, str(tmp_path / "report.md"))
    text = open(report, encoding="utf-8").read()
    assert "SYNTHETICALLY_VALIDATED" in text
    assert "Synthetic evidence" in text


def test_real_model_protocol_requires_checkpoint(tmp_path):
    with pytest.raises(ValidationError):
        ProtocolSpec(
            name="real",
            model_id="qwen",
            model_mode="real_model",
            variants=["baseline"],
            seeds=[1],
        )


def test_protocol_rejects_unmeasured_metrics(tmp_path):
    registry = ExperimentRegistry(str(tmp_path / "experiments.jsonl"))
    spec = ProtocolSpec(name="bad", model_id="m", variants=["v"], seeds=[1])
    run = MultiSeedProtocol(spec, registry)
    with pytest.raises(ProtocolError):
        run.run(lambda variant, seed: {"metrics": {"loss": 1.0}, "metrics_source": "simulated"})


def test_insufficient_seeds_are_rejected():
    with pytest.raises(ValidationError):
        ProtocolSpec(name="few", model_id="m", variants=["v"], seeds=[1], min_seeds=3)
