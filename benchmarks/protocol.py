"""Reproducible multi-seed experiment protocol and public benchmark reports."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from benchmarks.experiment_registry import ExperimentRecord, ExperimentRegistry
from benchmarks.metrics import StatisticalSummary, summarize
from dynamic_moe_system.hardware import detect_hardware
from dynamic_moe_system.validation import ValidationStatus


class ProtocolError(ValueError):
    pass


class ProtocolSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    model_id: str
    model_mode: str = "synthetic"
    model_checkpoint: str | None = None
    dataset_ids: list[str] = Field(default_factory=list)
    dataset_versions: list[str] = Field(default_factory=list)
    variants: list[str] = Field(default_factory=list)
    seeds: list[int] = Field(default_factory=lambda: [42])
    metrics: list[str] = Field(default_factory=list)
    validation_status: str = ValidationStatus.UNIT_TESTED.value
    limitations: list[str] = Field(default_factory=list)
    min_seeds: int = 1

    @model_validator(mode="after")
    def _validate(self) -> ProtocolSpec:
        if not self.variants:
            raise ValueError("variants cannot be empty")
        if len(self.seeds) < self.min_seeds:
            raise ValueError(f"protocol requires at least {self.min_seeds} seeds")
        if self.model_mode == "real_model" and not self.model_checkpoint:
            raise ValueError("real_model protocol requires an explicit local checkpoint")
        if self.model_mode not in {"synthetic", "real_model"}:
            raise ValueError("model_mode must be synthetic or real_model")
        return self


@dataclass
class ProtocolRun:
    spec: ProtocolSpec
    records: list[ExperimentRecord]
    aggregates: dict[str, dict[str, StatisticalSummary]] = field(default_factory=dict)
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol": self.spec.model_dump(mode="json"),
            "records": [record.to_dict() for record in self.records],
            "aggregates": {
                variant: {metric: summary.to_dict() for metric, summary in metrics.items()}
                for variant, metrics in self.aggregates.items()
            },
            "report_path": self.report_path,
        }


def code_version() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def hardware_snapshot() -> dict[str, Any]:
    profile = detect_hardware()
    return {
        "device": str(profile.device),
        "device_type": profile.device_type,
        "device_name": profile.device_name,
        "cuda_available": profile.cuda_available,
        "gpu_count": profile.gpu_count,
        "vram_total_mb": profile.vram_total_mb,
        "ram_total_mb": profile.ram_total_mb,
        "ram_available_mb": profile.ram_available_mb,
        "recommended_dtype": str(profile.recommended_dtype),
        "platform": platform.platform(),
        "python": sys.version,
    }


def reproducibility_manifest(
    spec: ProtocolSpec,
    command: str,
    dataset_hashes: dict[str, str] | None = None,
    environment: dict[str, str] | None = None,
) -> dict[str, Any]:
    import torch

    return {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "code_version": code_version(),
        "command": command,
        "python": sys.version,
        "torch": torch.__version__,
        "hardware": hardware_snapshot(),
        "seeds": list(spec.seeds),
        "dataset_hashes": dict(dataset_hashes or {}),
        "environment_allowlist": dict(environment or {}),
        "model": {
            "id": spec.model_id,
            "mode": spec.model_mode,
            "checkpoint": spec.model_checkpoint,
        },
    }


class MultiSeedProtocol:
    def __init__(self, spec: ProtocolSpec, registry: ExperimentRegistry) -> None:
        self.spec = spec
        self.registry = registry

    def run(
        self,
        variant_fn: Callable[[str, int], dict[str, Any]],
        command: str = "",
        dataset_hashes: dict[str, str] | None = None,
    ) -> ProtocolRun:
        records: list[ExperimentRecord] = []
        for variant in self.spec.variants:
            for seed in self.spec.seeds:
                started = time.perf_counter()
                result = variant_fn(variant, seed)
                elapsed = time.perf_counter() - started
                metrics = result.get("metrics", {})
                if not metrics:
                    raise ProtocolError(f"Variant {variant} seed {seed} returned no metrics")
                if result.get("metrics_source", "measured") != "measured":
                    raise ProtocolError("Only measured metrics are accepted by the protocol")
                limitations = list(self.spec.limitations)
                if self.spec.model_mode == "synthetic":
                    limitations.append("Synthetic model/dataset; not evidence of real-LLM quality.")
                record = ExperimentRecord(
                    model_id=self.spec.model_id,
                    model_checkpoint=self.spec.model_checkpoint,
                    dataset_id=",".join(self.spec.dataset_ids) or "unspecified",
                    dataset_version=",".join(self.spec.dataset_versions) or "unspecified",
                    seed=seed,
                    hardware=hardware_snapshot(),
                    configuration={
                        "protocol": self.spec.name,
                        "variant": variant,
                        "spec": self.spec.model_dump(mode="json"),
                    },
                    metrics=metrics,
                    execution_time_sec=round(elapsed, 6),
                    validation_status=self.spec.validation_status,
                    limitations=limitations,
                    metrics_source="measured",
                    code_version=code_version(),
                    notes=json.dumps({"result": result.get("notes", "")}, ensure_ascii=False),
                )
                self.registry.add(record)
                records.append(record)
        aggregates = self._aggregate(records)
        return ProtocolRun(self.spec, records, aggregates)

    def _aggregate(self, records: list[ExperimentRecord]) -> dict[str, dict[str, StatisticalSummary]]:
        grouped: dict[str, dict[str, list[float]]] = {}
        for record in records:
            variant = str(record.configuration.get("variant", "unknown"))
            for metric, value in record.metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    grouped.setdefault(variant, {}).setdefault(metric, []).append(float(value))
        return {
            variant: {metric: summarize(values) for metric, values in metrics.items()}
            for variant, metrics in grouped.items()
        }


def write_benchmark_report(run: ProtocolRun, path: str) -> str:
    lines = [
        f"# Benchmark report: {run.spec.name}",
        "",
        f"- Model: `{run.spec.model_id}` ({run.spec.model_mode})",
        f"- Seeds: {run.spec.seeds}",
        f"- Validation status: `{run.spec.validation_status}`",
        f"- Records: {len(run.records)}",
        f"- Code version: `{code_version()}`",
        "",
        "## Aggregated metrics",
        "",
    ]
    metrics = sorted({metric for variant in run.aggregates.values() for metric in variant})
    variants = sorted(run.aggregates)
    if not metrics or not variants:
        lines.append("No metrics were produced.")
    else:
        lines.append("| Variant | " + " | ".join(metrics) + " |")
        lines.append("| :--- | " + " | ".join("---:" for _ in metrics) + " |")
        for variant in variants:
            cells = []
            for metric in metrics:
                summary = run.aggregates[variant].get(metric)
                if summary is None:
                    cells.append("—")
                else:
                    cells.append(f"{summary.mean:.6f} ± {summary.std:.6f}")
            lines.append(f"| {variant} | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in run.spec.limitations:
        lines.append(f"- {limitation}")
    if run.spec.model_mode == "synthetic":
        lines.append("- Synthetic evidence cannot be presented as a real-model improvement.")
    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path
