"""P0.5: versioned datasets, deduplication and contamination controls."""

from __future__ import annotations

import json

import pytest

from benchmarks.dataset_registry import (
    DatasetBuilder,
    DatasetSample,
    DatasetValidationError,
    DatasetVersion,
    load_jsonl_dataset,
    validate_dataset,
)
from benchmarks.datasets import get_all_versioned_datasets, get_versioned_dataset


def test_dataset_splits_are_disjoint_and_deduplicated():
    dataset = get_versioned_dataset("specialized", n_per_domain=500, seed=42)
    counts = dataset.counts()
    assert counts["train"] > 0
    assert counts["validation"] > 0
    assert counts["test"] > 0
    assert sum(counts.values()) >= 500
    assert dataset.provenance == "synthetic_generated"
    assert len(dataset.content_hash) == 64

    summary = validate_dataset(dataset)
    assert summary["valid"] is True
    prompts = {}
    for sample in dataset.samples:
        prompts.setdefault(sample.split, set()).add(sample.prompt.casefold())
    assert not (prompts["train"] & prompts["test"])
    assert not (prompts["train"] & prompts["validation"])


def test_builder_rejects_duplicates():
    builder = DatasetBuilder("test", "1", "synthetic_generated")
    assert builder.add("What is 1 + 1?", "2", "math") is True
    assert builder.add("what is 1 + 1?", "2", "math") is False


def test_manual_duplicate_dataset_fails_validation():
    sample = DatasetSample("Prompt long enough", "Target long enough", "math", "train")
    dataset = DatasetVersion(
        name="bad",
        version="1",
        provenance="synthetic_generated",
        samples=[sample, sample],
        domains=["math"],
    )
    with pytest.raises(DatasetValidationError, match="duplicate"):
        validate_dataset(dataset)


def test_prompt_contamination_across_splits_is_rejected():
    train = DatasetSample("Same prompt here", "First target", "math", "train")
    test = DatasetSample("Same prompt here", "Second target", "math", "test")
    validation = DatasetSample("Validation prompt", "Third target", "math", "validation")
    dataset = DatasetVersion(
        name="leaky",
        version="1",
        provenance="synthetic_generated",
        samples=[train, test, validation],
        domains=["math"],
    )
    with pytest.raises(DatasetValidationError, match="contamination"):
        validate_dataset(dataset)


def test_real_jsonl_loader_assigns_split_and_manifest(tmp_path):
    path = tmp_path / "dataset.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for index in range(10):
            handle.write(
                json.dumps(
                    {
                        "prompt": f"Prompt number {index}",
                        "target": f"Target number {index}",
                        "domain": "cuda",
                    }
                )
                + "\n"
            )
    dataset = load_jsonl_dataset(str(path), "real-fixture", "1.0.0", "curated")
    counts = dataset.counts()
    assert counts["test"] >= 1
    assert counts["train"] >= 1
    assert dataset.provenance == "curated"
    assert not dataset.limitations


def test_all_builtin_datasets_load():
    datasets = get_all_versioned_datasets(n_per_domain=50, seed=7)
    assert set(datasets) == {"general", "specialized"}
    for dataset in datasets.values():
        assert dataset.split("test")
