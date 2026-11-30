"""P0.3 regression: ablation metrics are measured, not hardcoded."""

from __future__ import annotations

import json

from experiments.ablation_study import run_ablation_study


def test_ablation_results_are_measured_and_versioned(tmp_path):
    output = tmp_path / "ablation.json"
    payload = run_ablation_study(str(output), seeds=(42,), limit=2)

    assert output.exists()
    assert payload["validation_status"] == "SYNTHETICALLY_VALIDATED"
    assert len(payload["records"]) == 6

    raw = output.read_text(encoding="utf-8")
    assert "spec_gain" not in raw

    for record in payload["records"]:
        assert record["metrics_source"] == "measured"
        assert record["seed"] == 42
        assert record["dataset_versions"]
        assert record["validation_status"] == "SYNTHETICALLY_VALIDATED"
        variant_summary = payload["variants"][record["variant"]]
        assert abs(
            record["metrics"]["specialization_gain"] - variant_summary["specialization_gain_mean"]
        ) < 1e-9

    teacher_only = [r for r in payload["records"] if r["variant"] == "2_Baseline_Teacher_Only"][0]
    assert abs(teacher_only["metrics"]["specialization_gain"]) < 1e-9
    assert teacher_only["teacher"]["local_model_modified"] is False

    registry_path = tmp_path / "experiments.jsonl"
    assert registry_path.exists()
    lines = [json.loads(line) for line in registry_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 6
    for line in lines:
        assert line["metrics_source"] == "measured"
