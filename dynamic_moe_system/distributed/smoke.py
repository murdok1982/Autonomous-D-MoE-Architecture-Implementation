"""Two-process gloo smoke test: real all-reduce, not a simulation.

Run::

    python -m dynamic_moe_system.distributed.smoke --world-size 2 --output /tmp/result.json
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from typing import Any

from dynamic_moe_system.distributed.process_group import destroy_process_group, free_port, init_process_group


def _worker(rank: int, world_size: int, port: int, output: str) -> None:
    import torch
    import torch.distributed as dist

    context = init_process_group(rank, world_size, backend="gloo", master_port=port)
    try:
        tensor = torch.ones(4, dtype=torch.float32) * (rank + 1)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        expected = float(sum(range(1, world_size + 1)))
        gathered: list[Any] = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, {"rank": rank, "value": float(tensor[0].item())})
        payload = {
            "rank": rank,
            "backend": context.backend,
            "reduced_value": float(tensor[0].item()),
            "expected": expected,
            "ok": abs(float(tensor[0].item()) - expected) < 1e-6,
            "gathered_ranks": sorted(item["rank"] for item in gathered if item),
        }
        path = f"{output}.rank{rank}.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
    finally:
        destroy_process_group()


def run(world_size: int = 2, output: str | None = None) -> dict[str, Any]:
    import torch.multiprocessing as mp

    output = output or os.path.join(tempfile.mkdtemp(prefix="dmoe-dist-"), "result.json")
    port = free_port()
    mp.spawn(_worker, args=(world_size, port, output), nprocs=world_size, join=True)
    results = []
    for rank in range(world_size):
        rank_path = f"{output}.rank{rank}.json"
        with open(rank_path, encoding="utf-8") as handle:
            results.append(json.load(handle))
        os.unlink(rank_path)
    summary = {
        "world_size": world_size,
        "backend": "gloo",
        "workers": results,
        "ok": all(item["ok"] for item in results)
        and all(item["gathered_ranks"] == list(range(world_size)) for item in results),
    }
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    summary = run(args.world_size, args.output)
    print(json.dumps(summary, indent=2))
    if not summary["ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
