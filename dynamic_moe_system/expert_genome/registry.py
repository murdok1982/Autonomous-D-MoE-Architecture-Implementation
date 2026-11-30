"""Atomic JSON registry for expert genomes with version history."""

from __future__ import annotations

import json
import os
import threading
from typing import Any, List

from dynamic_moe_system.expert_genome.models import (
    VALID_GENOME_TRANSITIONS,
    ExpertGenome,
    GenomeState,
    GenomeTransitionError,
    utc_now,
)


class GenomeRegistry:
    SCHEMA_VERSION = 1

    def __init__(self, path: str, max_revisions: int = 50) -> None:
        self.path = os.path.abspath(os.path.expanduser(path))
        self.max_revisions = max_revisions
        self._lock = threading.RLock()
        self._genomes: dict[str, ExpertGenome] = {}
        self._revisions: dict[str, list[dict[str, Any]]] = {}
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as handle:
            payload = json.load(handle)
        if not isinstance(payload, dict) or not isinstance(payload.get("genomes", []), list):
            raise ValueError("Genome registry root must be an object with a genomes list")
        for item in payload.get("genomes", []):
            genome = ExpertGenome.from_dict(item)
            self._genomes[genome.expert_id] = genome
        revisions = payload.get("revisions", {})
        if not isinstance(revisions, dict):
            raise ValueError("Genome registry revisions must be an object")
        self._revisions = revisions

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "genomes": [genome.to_dict() for genome in self._genomes.values()],
            "revisions": self._revisions,
        }
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)

    def register(self, genome: ExpertGenome) -> ExpertGenome:
        with self._lock:
            if genome.expert_id in self._genomes:
                raise ValueError(f"Genome {genome.expert_id} already registered")
            self._genomes[genome.expert_id] = genome
            self._revisions[genome.expert_id] = []
            self._save()
            return genome

    def get(self, expert_id: str) -> ExpertGenome:
        with self._lock:
            try:
                return self._genomes[expert_id].model_copy(deep=True)
            except KeyError as exc:
                raise KeyError(f"Unknown genome {expert_id}") from exc

    def list(self, state: GenomeState | str | None = None, domain: str | None = None) -> list[ExpertGenome]:
        with self._lock:
            genomes = [genome.model_copy(deep=True) for genome in self._genomes.values()]
        if state is not None:
            value = state.value if isinstance(state, GenomeState) else str(state)
            genomes = [genome for genome in genomes if genome.lifecycle_state.value == value]
        if domain is not None:
            genomes = [genome for genome in genomes if genome.domain == domain]
        return sorted(genomes, key=lambda genome: (genome.generation, genome.created_at, genome.expert_id))

    def put(self, genome: ExpertGenome, reason: str = "") -> ExpertGenome:
        """Persist a new version, retaining the previous snapshot."""
        with self._lock:
            current = self._genomes.get(genome.expert_id)
            if current is None:
                raise KeyError(f"Unknown genome {genome.expert_id}")
            if genome.version <= current.version:
                genome = genome.model_copy(update={"version": current.version + 1})
            genome.updated_at = utc_now()
            history = self._revisions.setdefault(genome.expert_id, [])
            history.append({"reason": reason, "at": utc_now(), "genome": current.to_dict()})
            self._revisions[genome.expert_id] = history[-self.max_revisions :]
            self._genomes[genome.expert_id] = genome
            self._save()
            return genome.model_copy(deep=True)

    def transition(self, expert_id: str, state: GenomeState | str, reason: str = "") -> ExpertGenome:
        with self._lock:
            genome = self._genomes[expert_id].model_copy(deep=True)
            target = GenomeState(state)
            current = genome.lifecycle_state
            if target not in VALID_GENOME_TRANSITIONS[current]:
                raise GenomeTransitionError(f"Illegal genome transition {current.value} -> {target.value}")
            genome.lifecycle_state = target
            genome.state_history.append({"state": target.value, "at": utc_now(), "reason": reason})
            return self.put(genome, reason=f"transition:{reason}")

    def rollback(self, expert_id: str, version: int | None = None) -> ExpertGenome:
        """Restore a previous genome revision (weights artifacts stay immutable)."""
        with self._lock:
            history = self._revisions.get(expert_id, [])
            if not history:
                raise ValueError(f"No revisions available for {expert_id}")
            if version is None:
                snapshot = history[-1]["genome"]
            else:
                matches = [item for item in history if item["genome"]["version"] == version]
                if not matches:
                    raise ValueError(f"Version {version} not found for {expert_id}")
                snapshot = matches[-1]["genome"]
            restored = ExpertGenome.from_dict(snapshot)
            restored.version = self._genomes[expert_id].version + 1
            restored.lifecycle_state = GenomeState.ROLLED_BACK
            restored.state_history.append({"state": GenomeState.ROLLED_BACK.value, "at": utc_now(), "reason": f"rollback:{version}"})
            self._genomes[expert_id] = restored
            self._save()
            return restored.model_copy(deep=True)

    def revisions(self, expert_id: str) -> List[dict[str, Any]]:
        with self._lock:
            return list(self._revisions.get(expert_id, []))

    def __len__(self) -> int:
        with self._lock:
            return len(self._genomes)
