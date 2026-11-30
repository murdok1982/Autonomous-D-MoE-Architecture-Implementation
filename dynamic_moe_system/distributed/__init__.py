"""Distributed prerequisites: process groups, placement and sharded checkpoints.

Only the gloo smoke test and sharded checkpoint round-trip are executed in this
repository.  Multi-GPU training and expert-parallel inference are NOT claimed.
"""

from dynamic_moe_system.distributed.checkpoint_shard import (
    ShardError,
    ShardManifest,
    list_shards,
    load_sharded,
    save_sharded,
)
from dynamic_moe_system.distributed.expert_placement import (
    ExpertPlacement,
    ExpertPlacementPlanner,
    PlacementPlan,
)
from dynamic_moe_system.distributed.process_group import (
    DistributedContext,
    DistributedUnavailable,
    all_reduce_sum,
    barrier,
    destroy_process_group,
    init_process_group,
    is_initialized,
    rank,
    world_size,
)

__all__ = [
    "DistributedContext",
    "DistributedUnavailable",
    "ExpertPlacement",
    "ExpertPlacementPlanner",
    "PlacementPlan",
    "ShardError",
    "ShardManifest",
    "all_reduce_sum",
    "barrier",
    "destroy_process_group",
    "init_process_group",
    "is_initialized",
    "list_shards",
    "load_sharded",
    "rank",
    "save_sharded",
    "world_size",
]
