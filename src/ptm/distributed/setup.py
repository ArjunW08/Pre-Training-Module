"""Process group init (torchrun env), rank/device helpers."""

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistInfo:
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def ddp(self) -> bool:
        return self.world_size > 1


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def init(device: str = "auto", backend: str = "nccl") -> DistInfo:
    """Join the process group when started by torchrun (it sets RANK); otherwise one process."""
    if "RANK" not in os.environ:
        return DistInfo(0, 0, 1, pick_device(device))
    rank, local_rank = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    dist.init_process_group(backend=backend)
    torch.cuda.set_device(local_rank)
    return DistInfo(rank, local_rank, int(os.environ["WORLD_SIZE"]), torch.device("cuda", local_rank))


def all_reduce_mean(value: torch.Tensor, info: DistInfo) -> torch.Tensor:
    if info.ddp:
        dist.all_reduce(value, op=dist.ReduceOp.AVG)
    return value


def barrier(info: DistInfo) -> None:
    if info.ddp:
        dist.barrier()


def broadcast_flag(flag: bool, info: DistInfo) -> bool:
    """Rank 0's value of flag, on every rank."""
    if not info.ddp:
        return flag
    value = torch.tensor(float(flag), device=info.device)
    dist.broadcast(value, src=0)
    return bool(value.item())


def all_reduce_min(value: int, info: DistInfo) -> int:
    if not info.ddp:
        return value
    tensor = torch.tensor(value, device=info.device)
    dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
    return int(tensor.item())


def cleanup(info: DistInfo) -> None:
    if info.ddp:
        dist.destroy_process_group()
