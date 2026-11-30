"""Real torch.distributed helpers (gloo/nccl), explicitly single-host tested."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from typing import Any


class DistributedUnavailable(RuntimeError):
    pass


@dataclass
class DistributedContext:
    backend: str
    rank: int
    world_size: int
    master_addr: str
    master_port: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "rank": self.rank,
            "world_size": self.world_size,
            "master_addr": self.master_addr,
            "master_port": self.master_port,
        }


def _torch_distributed():
    try:
        import torch.distributed as dist
    except ImportError as exc:  # pragma: no cover
        raise DistributedUnavailable("PyTorch distributed is not available") from exc
    return dist


def init_process_group(
    rank: int,
    world_size: int,
    backend: str = "gloo",
    master_addr: str = "127.0.0.1",
    master_port: int = 29500,
) -> DistributedContext:
    dist = _torch_distributed()
    if backend == "nccl" and not __import__("torch").cuda.is_available():
        raise DistributedUnavailable("nccl backend requires CUDA")
    if world_size > 1 and backend == "nccl":
        os.environ.setdefault("MASTER_ADDR", master_addr)
        os.environ.setdefault("MASTER_PORT", str(master_port))
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://{master_addr}:{master_port}",
        rank=rank,
        world_size=world_size,
    )
    return DistributedContext(backend, rank, world_size, master_addr, master_port)


def destroy_process_group() -> None:
    dist = _torch_distributed()
    if dist.is_initialized():
        dist.destroy_process_group()


def all_reduce_sum(tensor: Any) -> Any:
    dist = _torch_distributed()
    if not dist.is_initialized():
        raise DistributedUnavailable("Process group is not initialized")
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def barrier() -> None:
    dist = _torch_distributed()
    if dist.is_initialized():
        dist.barrier()


def is_initialized() -> bool:
    dist = _torch_distributed()
    return dist.is_initialized()


def rank() -> int:
    dist = _torch_distributed()
    return dist.get_rank() if dist.is_initialized() else 0


def world_size() -> int:
    dist = _torch_distributed()
    return dist.get_world_size() if dist.is_initialized() else 1


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
