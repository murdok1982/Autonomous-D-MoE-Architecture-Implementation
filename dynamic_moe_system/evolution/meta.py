"""Meta-learning over evolution strategies.

The bandit only selects *which* strategy to try next.  It has no authority to
promote changes: every rollout still goes through experiments and policies.
Rewards must include quality penalties, not throughput alone.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class EvolutionStrategy(str, Enum):
    CREATE = "create"
    SPLIT = "split"
    MUTATE = "mutate"
    MERGE = "merge"
    MAINTAIN = "maintain"
    ROUTING = "routing"


@dataclass
class StrategyStats:
    strategy: str
    pulls: int = 0
    total_reward: float = 0.0
    rewards: list[float] = field(default_factory=list)

    @property
    def mean_reward(self) -> float:
        return self.total_reward / self.pulls if self.pulls else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "pulls": self.pulls,
            "total_reward": self.total_reward,
            "mean_reward": self.mean_reward,
            "rewards": list(self.rewards[-100:]),
        }


class MetaLearner:
    def __init__(
        self,
        path: str,
        strategy: str = "ucb",
        exploration_alpha: float = 0.5,
        strategies: list[str] | None = None,
    ) -> None:
        if strategy not in {"ucb", "epsilon_greedy", "greedy"}:
            raise ValueError(f"Unknown strategy selector {strategy}")
        self.path = os.path.abspath(os.path.expanduser(path))
        self.strategy = strategy
        self.exploration_alpha = exploration_alpha
        self.stats: dict[str, StrategyStats] = {
            name: StrategyStats(name)
            for name in (strategies or [member.value for member in EvolutionStrategy])
        }
        self._total_pulls = 0
        self._explored: set[str] = set()
        self._load()

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path, encoding="utf-8") as handle:
            payload = json.load(handle)
        for name, item in payload.get("strategies", {}).items():
            self.stats[name] = StrategyStats(
                strategy=name,
                pulls=int(item.get("pulls", 0)),
                total_reward=float(item.get("total_reward", 0.0)),
                rewards=list(item.get("rewards", [])),
            )
        self._total_pulls = int(payload.get("total_pulls", 0))

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        payload = {
            "schema_version": 1,
            "strategy": self.strategy,
            "exploration_alpha": self.exploration_alpha,
            "total_pulls": self._total_pulls,
            "strategies": {name: stats.to_dict() for name, stats in self.stats.items()},
        }
        temporary = self.path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        os.replace(temporary, self.path)

    def select(self, available: list[str] | None = None, seed: int | None = None) -> str:
        names = available or list(self.stats)
        if not names:
            raise ValueError("No strategies available")
        for name in names:
            if name not in self.stats:
                self.stats[name] = StrategyStats(name)
        # Always explore each strategy once.
        for name in names:
            if self.stats[name].pulls == 0 and name not in self._explored:
                self._explored.add(name)
                return name
        if self.strategy == "greedy":
            return max(names, key=lambda name: self.stats[name].mean_reward)
        if self.strategy == "epsilon_greedy":
            import random

            rng = random.Random(seed)
            if rng.random() < 0.1:
                return rng.choice(names)
            return max(names, key=lambda name: self.stats[name].mean_reward)
        log_total = math.log(max(self._total_pulls, 1))
        return max(
            names,
            key=lambda name: self.stats[name].mean_reward
            + self.exploration_alpha * math.sqrt(log_total / self.stats[name].pulls),
        )

    def record(self, strategy: str, reward: float, metadata: dict[str, Any] | None = None) -> StrategyStats:
        if not math.isfinite(reward):
            raise ValueError("Reward must be finite")
        stats = self.stats.setdefault(strategy, StrategyStats(strategy))
        stats.pulls += 1
        stats.total_reward += reward
        stats.rewards.append(reward)
        self._total_pulls += 1
        self._explored.add(strategy)
        self._save()
        return stats

    def best(self) -> StrategyStats:
        return max(self.stats.values(), key=lambda stats: stats.mean_reward)

    def snapshot(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "total_pulls": self._total_pulls,
            "strategies": {name: stats.to_dict() for name, stats in self.stats.items()},
        }
