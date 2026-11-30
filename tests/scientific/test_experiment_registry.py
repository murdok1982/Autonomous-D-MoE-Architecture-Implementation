"""AC-25: reproducible experiment registry."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from benchmarks.experiment_registry import ExperimentRecord, ExperimentRegistry
from dynamic_moe_system.validation import ValidationStatus


def _record(**overrides):
    payload = dict(
        model_id="synthetic://MockMoEModel",
        model_checkpoint=None,
        dataset_id="dmoE-general",
        dataset_version="2.0.0",
        seed=42,
        hardware={"device": "cpu"},
        configuration={"lr": 1e-3},
        metrics={"loss": 1.0},
        execution_time_sec=1.5,
        validation_status=ValidationStatus.SYNTHETICALLY_VALIDATED.value,
        limitations=["synthetic only"],
        metrics_source="measured",
        code_version="dMoE-2.0",
    )
    payload.update(overrides)
    return ExperimentRecord(**payload)


def test_record_contains_all_required_fields():
    record = _record()
    payload = record.to_dict()
    for key in (
        "experiment_id",
        "timestamp",
        "model_id",
        "model_checkpoint",
        "dataset_id",
        "dataset_version",
        "seed",
        "hardware",
        "configuration",
        "metrics",
        "execution_time_sec",
        "validation_status",
        "limitations",
        "metrics_source",
    ):
        assert key in payload


def test_non_measured_metrics_are_rejected():
    with pytest.raises(ValidationError):
        _record(metrics_source="hardcoded")


def test_registry_is_append_only_and_immutable(tmp_path):
    registry = ExperimentRegistry(str(tmp_path / "experiments.jsonl"))
    record = _record()
    registry.add(record)
    assert registry.get(record.experiment_id) is not None
    with pytest.raises(ValueError):
        registry.add(record)


def test_batch_registry_persists_across_instances(tmp_path):
    path = str(tmp_path / "experiments.jsonl")
    registry = ExperimentRegistry(path)
    records = [_record(seed=seed) for seed in (1, 2, 3)]
    assert registry.add_many(records) == 3
    reopened = ExperimentRegistry(path)
    assert len(reopened.all()) == 3
