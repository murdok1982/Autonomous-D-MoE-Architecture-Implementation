"""Domain-aware replay buffer with deduplication and memory budget."""

from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ReplaySample:
    prompt: str
    target: str
    domain: str
    provenance: str = "unknown"
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def key(self) -> str:
        normalized = " ".join(
            [self.prompt.casefold().strip(), self.target.casefold().strip(), self.domain.casefold().strip()]
        )
        return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

    def approx_bytes(self) -> int:
        return len(self.prompt.encode("utf-8")) + len(self.target.encode("utf-8")) + 128


class ReplayBuffer:
    """Bounded, deduplicated buffer with domain-balanced sampling."""

    def __init__(self, capacity: int = 512, max_bytes: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.max_bytes = max_bytes
        self._samples: list[ReplaySample] = []
        self._seen: set[str] = set()

    @property
    def samples(self) -> list[ReplaySample]:
        return list(self._samples)

    def __len__(self) -> int:
        return len(self._samples)

    def _evict_if_needed(self) -> None:
        while len(self._samples) > self.capacity:
            self._remove_at(0)
        if self.max_bytes is not None:
            while self._samples and sum(s.approx_bytes() for s in self._samples) > self.max_bytes:
                self._remove_at(0)

    def _remove_at(self, index: int) -> None:
        sample = self._samples.pop(index)
        self._seen.discard(sample.key())

    def add(
        self,
        prompt: str,
        target: str,
        domain: str = "general",
        provenance: str = "unknown",
        weight: float = 1.0,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        sample = ReplaySample(
            prompt=prompt.strip(),
            target=target.strip(),
            domain=domain,
            provenance=provenance,
            weight=weight,
            metadata=dict(metadata or {}),
        )
        if not sample.prompt or not sample.target:
            return False
        key = sample.key()
        if key in self._seen:
            return False
        self._seen.add(key)
        self._samples.append(sample)
        self._evict_if_needed()
        return True

    def add_many(self, samples: Iterable[dict[str, Any]]) -> int:
        added = 0
        for item in samples:
            ok = self.add(
                prompt=str(item.get("prompt", "")),
                target=str(item.get("target") or item.get("answer") or ""),
                domain=str(item.get("domain", "general")),
                provenance=str(item.get("provenance", "unknown")),
                weight=float(item.get("weight", 1.0)),
                metadata=item.get("metadata"),
            )
            added += int(ok)
        return added

    def domains(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sample in self._samples:
            counts[sample.domain] = counts.get(sample.domain, 0) + 1
        return counts

    def sample(self, n: int, balanced: bool = True, seed: int | None = None) -> list[ReplaySample]:
        if n <= 0 or not self._samples:
            return []
        rng = random.Random(seed)
        if not balanced:
            indices = list(range(len(self._samples)))
            rng.shuffle(indices)
            return [self._samples[i] for i in indices[:n]]

        by_domain: dict[str, list[ReplaySample]] = {}
        for sample in self._samples:
            by_domain.setdefault(sample.domain, []).append(sample)
        domain_names = sorted(by_domain)
        rng.shuffle(domain_names)
        selected: list[ReplaySample] = []
        cursor = 0
        while len(selected) < n:
            progressed = False
            for domain in domain_names:
                pool = by_domain[domain]
                if cursor < len(pool):
                    selected.append(pool[cursor])
                    progressed = True
                    if len(selected) >= n:
                        break
            if not progressed:
                break
            cursor += 1
        return selected

    def to_dicts(self) -> list[dict[str, Any]]:
        return [
            {
                "prompt": s.prompt,
                "target": s.target,
                "domain": s.domain,
                "provenance": s.provenance,
                "weight": s.weight,
                "metadata": s.metadata,
            }
            for s in self._samples
        ]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        directory = os.path.dirname(os.path.abspath(path))
        fd, temp_path = tempfile.mkstemp(prefix=".replay-", suffix=".jsonl", dir=directory)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                for sample in self._samples:
                    handle.write(json.dumps({**sample.__dict__}, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def load(self, path: str) -> int:
        loaded = 0
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                loaded += int(
                    self.add(
                        prompt=payload.get("prompt", ""),
                        target=payload.get("target", ""),
                        domain=payload.get("domain", "general"),
                        provenance=payload.get("provenance", "unknown"),
                        weight=float(payload.get("weight", 1.0)),
                        metadata=payload.get("metadata"),
                    )
                )
        return loaded

    def clear(self) -> None:
        self._samples.clear()
        self._seen.clear()
