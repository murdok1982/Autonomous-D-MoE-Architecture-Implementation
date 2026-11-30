"""Lineage graph over expert genomes."""

from __future__ import annotations

from collections import defaultdict, deque
from typing import Any, Iterable

from dynamic_moe_system.expert_genome.models import ExpertGenome


class LineageError(ValueError):
    pass


class LineageGraph:
    def __init__(self, genomes: Iterable[ExpertGenome] = ()) -> None:
        self.genomes: dict[str, ExpertGenome] = {}
        self.children: dict[str, set[str]] = defaultdict(set)
        for genome in genomes:
            self.add(genome)

    def add(self, genome: ExpertGenome) -> None:
        known = set(self.genomes)
        if genome.expert_id in self.genomes:
            raise LineageError(f"Duplicate genome {genome.expert_id}")
        missing = [parent for parent in genome.parent_ids if parent not in known]
        if missing:
            raise LineageError(f"Unknown parents {missing} for {genome.expert_id}")
        for parent in genome.parent_ids:
            if self._reaches(genome.expert_id, parent):
                raise LineageError(f"Cycle detected adding {genome.expert_id}")
        self.genomes[genome.expert_id] = genome
        for parent in genome.parent_ids:
            self.children[parent].add(genome.expert_id)

    def _reaches(self, start: str, target: str) -> bool:
        queue = deque([start])
        seen: set[str] = set()
        while queue:
            current = queue.popleft()
            if current == target:
                return True
            if current in seen:
                continue
            seen.add(current)
            queue.extend(self.genomes.get(current, ExpertGenome(expert_id=current)).parent_ids)
        return False

    def ancestors(self, expert_id: str, max_depth: int | None = None) -> list[str]:
        result: list[str] = []
        queue = deque((parent, 1) for parent in self.genomes[expert_id].parent_ids)
        while queue:
            node, depth = queue.popleft()
            if node in result:
                continue
            result.append(node)
            if max_depth is None or depth < max_depth:
                queue.extend((parent, depth + 1) for parent in self.genomes[node].parent_ids)
        return result

    def descendants(self, expert_id: str, max_depth: int | None = None) -> list[str]:
        result: list[str] = []
        queue = deque((child, 1) for child in self.children[expert_id])
        while queue:
            node, depth = queue.popleft()
            if node in result:
                continue
            result.append(node)
            if max_depth is None or depth < max_depth:
                queue.extend((child, depth + 1) for child in self.children[node])
        return result

    def roots(self) -> list[str]:
        return sorted(node for node, genome in self.genomes.items() if not genome.parent_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parents": {node: list(genome.parent_ids) for node, genome in self.genomes.items()},
            "children": {node: sorted(children) for node, children in self.children.items()},
        }
