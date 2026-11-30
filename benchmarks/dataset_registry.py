"""Versioned datasets with disjoint splits and contamination controls.

Built-in generated data is explicitly labelled ``synthetic_generated``.  It is
useful for regression tests and pipeline validation, never as evidence of
real-world generalisation.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field


class DatasetValidationError(ValueError):
    """Raised when a dataset violates schema, dedup or contamination rules."""


@dataclass
class DatasetSample:
    prompt: str
    target: str
    domain: str
    split: str = "train"
    provenance: str = "synthetic_generated"

    def key(self) -> str:
        normalized = " ".join(
            [self.prompt.casefold().strip(), self.target.casefold().strip(), self.domain.casefold().strip()]
        )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class DatasetVersion:
    name: str
    version: str
    provenance: str
    samples: list[DatasetSample] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    content_hash: str = ""
    limitations: list[str] = field(default_factory=list)

    def split(self, name: str) -> list[DatasetSample]:
        return [sample for sample in self.samples if sample.split == name]

    def counts(self) -> dict[str, int]:
        result: dict[str, int] = {}
        for sample in self.samples:
            result[sample.split] = result.get(sample.split, 0) + 1
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "version": self.version,
            "provenance": self.provenance,
            "domains": list(self.domains),
            "created_at": self.created_at,
            "content_hash": self.content_hash,
            "limitations": list(self.limitations),
            "counts": self.counts(),
            "samples": [sample.to_dict() for sample in self.samples],
        }

    def to_jsonl(self, path: str) -> str:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            for sample in self.samples:
                handle.write(json.dumps(sample.to_dict(), ensure_ascii=False) + "\n")
        manifest = {key: value for key, value in self.to_dict().items() if key != "samples"}
        with open(path + ".manifest.json", "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        return path


def _hash_samples(samples: Sequence[DatasetSample]) -> str:
    digests = sorted(sample.key() for sample in samples)
    return hashlib.sha256("".join(digests).encode("utf-8")).hexdigest()


def validate_dataset(dataset: DatasetVersion) -> dict[str, object]:
    """Validate dedup, splits and contamination; return an audit summary."""
    if not dataset.samples:
        raise DatasetValidationError("Dataset is empty.")
    seen: dict[str, DatasetSample] = {}
    duplicates = 0
    for sample in dataset.samples:
        if not sample.prompt.strip() or not sample.target.strip():
            raise DatasetValidationError("Dataset contains empty prompt/target.")
        if sample.split not in {"train", "validation", "test"}:
            raise DatasetValidationError(f"Invalid split: {sample.split}")
        key = sample.key()
        if key in seen:
            duplicates += 1
            continue
        seen[key] = sample
    if duplicates:
        raise DatasetValidationError(f"Dataset contains {duplicates} duplicate sample(s).")

    prompt_hashes: dict[str, set[str]] = {}
    for sample in dataset.samples:
        prompt_hash = hashlib.sha256(sample.prompt.casefold().strip().encode("utf-8")).hexdigest()
        prompt_hashes.setdefault(sample.split, set()).add(prompt_hash)
    train_test_overlap = prompt_hashes.get("train", set()) & prompt_hashes.get("test", set())
    train_val_overlap = prompt_hashes.get("train", set()) & prompt_hashes.get("validation", set())
    if train_test_overlap or train_val_overlap:
        raise DatasetValidationError(
            f"Prompt contamination detected: train/test={len(train_test_overlap)}, "
            f"train/validation={len(train_val_overlap)}"
        )
    if not dataset.split("test"):
        raise DatasetValidationError("Dataset has no held-out test split.")

    return {
        "valid": True,
        "counts": dataset.counts(),
        "domains": sorted({sample.domain for sample in dataset.samples}),
        "content_hash": _hash_samples(dataset.samples),
    }


class DatasetBuilder:
    def __init__(self, name: str, version: str, provenance: str) -> None:
        if provenance not in {"synthetic_generated", "real", "curated"}:
            raise DatasetValidationError(f"Unknown provenance: {provenance}")
        self.name = name
        self.version = version
        self.provenance = provenance
        self._samples: list[DatasetSample] = []
        self._seen: set[str] = set()

    def add(self, prompt: str, target: str, domain: str, split: str = "train") -> bool:
        sample = DatasetSample(
            prompt=prompt.strip(),
            target=target.strip(),
            domain=domain,
            split=split,
            provenance=self.provenance,
        )
        if not sample.prompt or not sample.target:
            return False
        key = sample.key()
        if key in self._seen:
            return False
        self._seen.add(key)
        self._samples.append(sample)
        return True

    def add_many(self, samples: Iterable[dict[str, str] | DatasetSample]) -> int:
        added = 0
        for item in samples:
            if isinstance(item, DatasetSample):
                ok = self.add(item.prompt, item.target, item.domain, item.split)
            else:
                ok = self.add(
                    item.get("prompt", ""),
                    item.get("target") or item.get("answer", ""),
                    item.get("domain", "general"),
                    item.get("split", "train"),
                )
            added += int(ok)
        return added

    def assign_splits(self, seed: int = 42, train: float = 0.70, validation: float = 0.15) -> None:
        if not (0.0 < train < 1.0 and 0.0 <= validation < 1.0 and train + validation < 1.0):
            raise DatasetValidationError("Invalid split ratios.")
        indices = list(range(len(self._samples)))
        random.Random(seed).shuffle(indices)
        n_train = max(1, int(len(indices) * train))
        n_val = max(1, int(len(indices) * validation)) if len(indices) >= 3 else 0
        for rank, index in enumerate(indices):
            if rank < n_train:
                split = "train"
            elif rank < n_train + n_val:
                split = "validation"
            else:
                split = "test"
            self._samples[index].split = split

    def build(self) -> DatasetVersion:
        dataset = DatasetVersion(
            name=self.name,
            version=self.version,
            provenance=self.provenance,
            samples=list(self._samples),
            domains=sorted({sample.domain for sample in self._samples}),
            limitations=(
                ["Synthetic generated data. Not evidence of real-world generalisation."]
                if self.provenance == "synthetic_generated"
                else []
            ),
        )
        summary = validate_dataset(dataset)
        dataset.content_hash = str(summary["content_hash"])
        return dataset


def load_jsonl_dataset(
    path: str,
    name: str,
    version: str,
    provenance: str,
    seed: int = 42,
) -> DatasetVersion:
    """Load a real/curated JSONL dataset and assign deterministic splits."""
    builder = DatasetBuilder(name=name, version=version, provenance=provenance)
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetValidationError(f"Invalid JSON at line {line_number}: {exc}") from exc
            prompt = payload.get("prompt")
            target = payload.get("target") or payload.get("answer")
            domain = payload.get("domain", "general")
            if not prompt or not target:
                raise DatasetValidationError(f"Missing prompt/target at line {line_number}")
            split = payload.get("split")
            if split:
                builder.add(prompt, target, domain, split)
            else:
                builder.add(prompt, target, domain, "train")
    if not any(sample.split != "train" for sample in builder._samples):
        builder.assign_splits(seed=seed)
    return builder.build()
