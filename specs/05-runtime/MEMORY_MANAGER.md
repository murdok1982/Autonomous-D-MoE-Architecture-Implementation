# Memory Manager — D-MoE 3.0

- **Status:** `IMPLEMENTED` / `TESTED`
- **Scope:** L1/L2/L3 expert storage, eviction, leases, persistence.
- **Implementation:** `dynamic_moe_system/runtime/memory.py`
- **Verification:** `pytest tests/unit/test_memory_manager.py -q`
- **Limitations:** L2 is a bookkeeping tier, not a separate device; no GPU memory manager.

---

## 1. Tiers

| Tier | Backing | Meaning |
| :--- | :--- | :--- |
| L1 | RAM | Loaded, hot |
| L2 | RAM | Warm, separate budget |
| L3 | Disk | Cold safetensors |

The manager maintains a single `payload` per entry; the tier label records intended residency. This is a simplification: L1 and L2 share process RAM.

## 2. API

`ExpertMemoryManager`:

| Method | Behavior |
| :--- | :--- |
| `register(id, payload, pinned)` | Write L3 safetensors, create entry |
| `acquire(id)` | Load to L1/L2, increment lease, return tensors |
| `release(id)` | Decrement lease |
| `evict(id)` | Remove payload/entry |
| `prefetch(popular)` | Load popular entries |
| `metrics()` | Counts, bytes, pressure |
| `pressure()` | L1 usage ratio |

## 3. Eviction

Policies:

- `lru`: least recently used;
- `lfu`: least frequently used;
- `hybrid`: weighted recency/frequency.

Victim selection excludes leased and pinned entries. `_make_room()` demotes L1 → L2 before evicting to disk. If an entry cannot fit even after eviction, `MemoryPressureError` is raised.

## 4. Safety

- Payloads are cloned to CPU contiguous tensors on register.
- L3 writes use temp file + `os.replace`.
- Paths are sanitized and confined to `l3_dir`.
- Leased entries are never evicted.
- Oversized expert registration is allowed; acquire under pressure fails explicitly.

## 5. Metrics

`metrics()` returns:

- entries and loaded counts;
- bytes by tier;
- evictions, loads, rejections;
- policy and pressure.

## 6. Evidence

Tests assert:

- exact L3 round-trip;
- leased expert never evicted;
- L1 pressure demotes to L2 before disk;
- oversized expert rejected under pressure.

## 7. Failure Behavior

| Condition | Behavior |
| :--- | :--- |
| Unknown expert | `KeyError` |
| Empty payload | `ValueError` |
| Lease held | Not evicted |
| No victim available | `MemoryPressureError` |
| Disk write fail | Exception; entry not registered |
| Corrupt L3 file | safetensors error |

## 8. Limitations

- L2 does not reserve physical memory.
- No async loading implementation despite config flag.
- No compression implementation despite config flag.
- No GPU/VRAM tier.
- No cross-process sharing.
- Metrics are approximate and in-process only.

## 9. Verification

```bash
pytest tests/unit/test_memory_manager.py -q
```
