"""Multi-level expert memory management (L1 device / L2 host / L3 disk).

Tensors are real: L3 stores safetensors on disk, L2/L1 hold in-process CPU/GPU
tensors.  The manager evicts only unleased entries and never drops an expert
that an active request or training step is using.  On a machine without a GPU,
L1 is still a byte-budgeted CPU tier; the accounting and eviction semantics are
identical, but no VRAM claim is made.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from dynamic_moe_system.security.paths import resolve_under_root


class MemoryPressureError(RuntimeError):
    pass


class EvictionError(RuntimeError):
    pass


class Tier(str, Enum):
    L1 = "L1"
    L2 = "L2"
    L3 = "L3"


def payload_nbytes(payload: dict[str, torch.Tensor]) -> int:
    return sum(tensor.numel() * tensor.element_size() for tensor in payload.values())


@dataclass
class MemoryEntry:
    expert_id: str
    size_bytes: int
    tier: Tier = Tier.L3
    payload: dict[str, torch.Tensor] | None = None
    access_count: int = 0
    last_access: float = field(default_factory=time.monotonic)
    leases: int = 0
    pinned: bool = False
    disk_path: str | None = None

    @property
    def loaded(self) -> bool:
        return self.payload is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "expert_id": self.expert_id,
            "size_bytes": self.size_bytes,
            "tier": self.tier.value,
            "loaded": self.loaded,
            "access_count": self.access_count,
            "last_access": self.last_access,
            "leases": self.leases,
            "pinned": self.pinned,
            "disk_path": self.disk_path,
        }


class ExpertMemoryManager:
    def __init__(
        self,
        l3_dir: str,
        l1_budget_bytes: int,
        l2_budget_bytes: int | None = None,
        eviction_policy: str = "hybrid",
        events: Any | None = None,
    ) -> None:
        if l1_budget_bytes <= 0:
            raise ValueError("l1_budget_bytes must be positive")
        self.l3_dir = os.path.abspath(os.path.expanduser(l3_dir))
        os.makedirs(self.l3_dir, exist_ok=True)
        self.l1_budget = int(l1_budget_bytes)
        self.l2_budget = int(l2_budget_bytes if l2_budget_bytes is not None else l1_budget_bytes)
        self.eviction_policy = eviction_policy
        if eviction_policy not in {"lru", "lfu", "hybrid"}:
            raise ValueError(f"Unknown eviction policy {eviction_policy}")
        self.events = events
        self._entries: dict[str, MemoryEntry] = {}
        self._lock = threading.RLock()
        self._evictions = 0
        self._loads = 0
        self._rejections = 0

    # Persistence ----------------------------------------------------------
    def _disk_path(self, expert_id: str) -> str:
        safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in expert_id)
        return str(resolve_under_root(self.l3_dir, f"{safe}.safetensors"))

    def register(self, expert_id: str, payload: dict[str, torch.Tensor], pinned: bool = False) -> MemoryEntry:
        if not payload:
            raise ValueError("Cannot register an empty expert payload")
        path = self._disk_path(expert_id)
        temporary = path + ".tmp"
        cloned = {name: tensor.detach().cpu().contiguous().clone() for name, tensor in payload.items()}
        save_file(cloned, temporary)
        os.replace(temporary, path)
        entry = MemoryEntry(
            expert_id=expert_id,
            size_bytes=payload_nbytes(cloned),
            tier=Tier.L3,
            payload=None,
            pinned=pinned,
            disk_path=path,
        )
        with self._lock:
            self._entries[expert_id] = entry
        return entry

    # Leases ---------------------------------------------------------------
    def acquire(self, expert_id: str) -> dict[str, torch.Tensor]:
        with self._lock:
            entry = self._entries.get(expert_id)
            if entry is None:
                raise KeyError(f"Unknown expert {expert_id}")
            self._ensure_loaded(entry)
            entry.leases += 1
            entry.access_count += 1
            entry.last_access = time.monotonic()
            assert entry.payload is not None
            return entry.payload

    def release(self, expert_id: str) -> None:
        with self._lock:
            entry = self._entries.get(expert_id)
            if entry is None:
                return
            entry.leases = max(0, entry.leases - 1)
            entry.last_access = time.monotonic()

    def _ensure_loaded(self, entry: MemoryEntry) -> None:
        if entry.loaded and entry.tier is Tier.L1:
            return
        if entry.loaded:
            # Promote from L2 to L1.
            self._make_room(entry.size_bytes, exclude={entry.expert_id})
            entry.tier = Tier.L1
            entry.last_access = time.monotonic()
            return
        self._make_room(entry.size_bytes, exclude={entry.expert_id})
        assert entry.disk_path is not None
        payload = load_file(entry.disk_path, device="cpu")
        entry.payload = payload
        entry.tier = Tier.L1
        self._loads += 1
        if self.events is not None:
            self.events.publish(
                "memory.load",
                actor="memory_manager",
                payload={"expert_id": entry.expert_id, "bytes": entry.size_bytes},
            )

    # Eviction -------------------------------------------------------------
    def _loaded_bytes(self, tier: Tier | None = None) -> int:
        return sum(
            entry.size_bytes
            for entry in self._entries.values()
            if entry.loaded and (tier is None or entry.tier is tier)
        )

    def _make_room(self, needed: int, exclude: set[str] | None = None) -> None:
        exclude = exclude or set()
        if needed > self.l1_budget:
            self._rejections += 1
            raise MemoryPressureError(
                f"Expert needs {needed} bytes but L1 budget is {self.l1_budget} bytes"
            )
        guard = 0
        while self._loaded_bytes(Tier.L1) + needed > self.l1_budget:
            candidate = self._select_victim(exclude, tier=Tier.L1)
            if candidate is None:
                self._rejections += 1
                raise MemoryPressureError(
                    f"Cannot free enough L1 memory for {needed} bytes; all resident experts are leased"
                )
            self._evict_entry(candidate, reason="l1_pressure")
            guard += 1
            if guard > len(self._entries) + 1:
                raise MemoryPressureError("Eviction did not converge")
        # Demoted entries live in L2 until they exceed the host budget.
        guard = 0
        while self._loaded_bytes(Tier.L2) > self.l2_budget:
            candidate = self._select_victim(exclude, tier=Tier.L2)
            if candidate is None:
                break
            self._evict_entry(candidate, reason="l2_pressure", from_l2=True)
            guard += 1
            if guard > len(self._entries) + 1:
                break

    def _select_victim(self, exclude: set[str], tier: Tier = Tier.L1) -> MemoryEntry | None:
        candidates = [
            entry
            for entry in self._entries.values()
            if entry.tier is tier
            and entry.loaded
            and not entry.pinned
            and entry.leases == 0
            and entry.expert_id not in exclude
        ]
        if not candidates:
            # Last resort: a pinned entry can be evicted only if it is not leased.
            candidates = [
                entry
                for entry in self._entries.values()
                if entry.tier is tier and entry.loaded and entry.leases == 0 and entry.expert_id not in exclude
            ]
        if not candidates:
            return None
        if self.eviction_policy == "lru":
            return min(candidates, key=lambda entry: entry.last_access)
        if self.eviction_policy == "lfu":
            return min(candidates, key=lambda entry: entry.access_count)
        return min(candidates, key=lambda entry: (entry.access_count, entry.last_access))

    def _evict_entry(self, entry: MemoryEntry, reason: str, from_l2: bool = False) -> None:
        if entry.leases > 0:
            raise EvictionError(f"Refusing to evict leased expert {entry.expert_id}")
        demoted = False
        if not from_l2 and entry.tier is Tier.L1 and self._loaded_bytes(Tier.L2) + entry.size_bytes <= self.l2_budget:
            entry.tier = Tier.L2
            demoted = True
        else:
            entry.payload = None
            entry.tier = Tier.L3
        self._evictions += 1
        if self.events is not None:
            self.events.publish(
                "memory.eviction",
                actor="memory_manager",
                payload={
                    "expert_id": entry.expert_id,
                    "reason": reason,
                    "bytes": entry.size_bytes,
                    "new_tier": entry.tier.value,
                    "demoted": demoted,
                },
            )

    def evict(self, expert_id: str) -> bool:
        with self._lock:
            entry = self._entries.get(expert_id)
            if entry is None or not entry.loaded:
                return False
            if entry.leases > 0:
                raise EvictionError(f"Expert {expert_id} has {entry.leases} active leases")
            self._evict_entry(entry, reason="manual", from_l2=True)
            return True

    def prefetch(self, popular: list[str]) -> list[str]:
        loaded: list[str] = []
        for expert_id in popular:
            with self._lock:
                entry = self._entries.get(expert_id)
                if entry is None or entry.loaded:
                    continue
                try:
                    self._ensure_loaded(entry)
                except MemoryPressureError:
                    break
                entry.access_count += 1
                loaded.append(expert_id)
        return loaded

    # Introspection --------------------------------------------------------
    def metrics(self) -> dict[str, Any]:
        with self._lock:
            l1 = self._loaded_bytes(Tier.L1)
            l2 = self._loaded_bytes(Tier.L2)
            return {
                "l1_budget_bytes": self.l1_budget,
                "l1_used_bytes": l1,
                "l1_pressure": round(l1 / self.l1_budget, 6),
                "l2_budget_bytes": self.l2_budget,
                "l2_used_bytes": l2,
                "l2_pressure": round(l2 / self.l2_budget, 6) if self.l2_budget else 0.0,
                "entries": len(self._entries),
                "resident": sum(1 for entry in self._entries.values() if entry.loaded),
                "evictions": self._evictions,
                "loads": self._loads,
                "rejections": self._rejections,
                "leased": sum(1 for entry in self._entries.values() if entry.leases > 0),
                "tiers": {
                    tier.value: sum(1 for entry in self._entries.values() if entry.tier is tier)
                    for tier in Tier
                },
            }

    def entry(self, expert_id: str) -> MemoryEntry:
        with self._lock:
            return self._entries[expert_id]

    def list_entries(self) -> list[MemoryEntry]:
        with self._lock:
            return list(self._entries.values())

    def pressure(self) -> float:
        return float(self.metrics()["l1_pressure"])
