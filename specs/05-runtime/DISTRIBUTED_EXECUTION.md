# Distributed Execution — D-MoE 3.0

- **Status:** `VERIFIED` for 2-process local gloo and shard reassembly; `BLOCKED` for multi-node/NCCL
- **Scope:** Process group smoke, sharded checkpoints, placement planning.
- **Implementation:** `dynamic_moe_system/distributed/{process_group,smoke,checkpoint_shard,expert_placement}.py`
- **Verification:** `pytest tests/integration/test_distributed_prereqs.py -q`; direct smoke run
- **Limitations:** No multi-node, NCCL, fault tolerance, elastic membership or expert-parallel execution.

---

## 1. What Is Actually Executed

| Capability | Evidence |
| :--- | :--- |
| gloo process group init/destroy | 2-process smoke |
| `all_reduce` sum | value 3.0, expected 3.0 |
| `all_gather_object` ranks | both ranks observed |
| Sharded safetensors save/load | exact tensor equality test |
| Shard corruption detection | SHA-256 mismatch test |
| Placement plan balance | deterministic planner test |

Measured smoke summary: `world_size=2`, `backend=gloo`, `ok=true`.

## 2. Process Group API

`process_group.py`:

- `init_process_group(rank, world_size, backend="gloo", master_addr, master_port)`;
- `destroy_process_group()`;
- `all_reduce_sum(tensor)`;
- `barrier()`;
- `rank()`, `world_size()`, `is_initialized()`;
- `free_port()`.

`DistributedUnavailable` is raised when torch.distributed is unavailable.

## 3. Smoke Test

`smoke.py`:

1. Allocates a free port.
2. Spawns `world_size` processes via `torch.multiprocessing`.
3. Each rank creates `ones * (rank + 1)`.
4. All-reduce sum.
5. All-gathers rank metadata.
6. Writes per-rank JSON.
7. Verifies reduced value and gathered ranks.

**Not tested:** network partitions, process death, NCCL, GPU tensors, multi-host clocks.

## 4. Sharded Checkpoints

`checkpoint_shard.py`:

- `save_sharded(state_dict, directory, world_size)`:
  - sorts tensor keys;
  - partitions tensors across shards;
  - writes each shard as safetensors;
  - writes a `ShardManifest` with per-shard SHA-256 and key→shard mapping.
- `load_sharded(directory, verify=True)`:
  - loads each shard;
  - verifies hashes;
  - reassembles the full state dict.
- `list_shards()`.

**Guarantee:** exact tensor equality after reassembly (tested). Corruption is detected before load.

## 5. Placement Planner

`ExpertPlacementPlanner`:

- assigns most-loaded experts first;
- balances rank load greedily;
- supports replication and pinned ranks;
- returns `balance_score` and warnings;
- labels `scope: PLANNED_NOT_EXECUTED`.

**Not implemented:** a runtime that consumes the plan and executes expert-parallel inference.

## 6. Failure Behavior

| Failure | Behavior |
| :--- | :--- |
| torch.distributed unavailable | `DistributedUnavailable` |
| Port in use | init error |
| Shard hash mismatch | `ShardError` |
| Missing shard | File error |
| world_size < 2 with enabled config | Config error |
| Expert load negative | ValueError |

## 7. Limitations

- Single host, CPU, gloo only.
- No NCCL or RDMA.
- No multi-node rendezvous, DNS, firewall or clock-skew handling.
- No fault tolerance or elastic scaling.
- Sharding is static and filesystem-based.
- Placement is not executed.
- No performance/scaling measurement.
- No distributed registry or inference plane.

## 8. Verification

```bash
pytest tests/integration/test_distributed_prereqs.py -q
python -m dynamic_moe_system.distributed.smoke --world-size 2
```
