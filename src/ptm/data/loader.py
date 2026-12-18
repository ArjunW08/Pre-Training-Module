"""Distributed-aware, resumable dataloader."""

import torch
from torch import Tensor

from ptm.data.datasets.memmap_dataset import MemmapDataset


class ShardLoader:
    """(B, T) batches that move through the shards in order.

    Each step all ranks read one round of world_size * B * T tokens; rank r takes
    the r-th slice. A shard is left when the next round does not fit, so every
    rank changes shard at the same step. After the last shard the loader starts
    again at the first and counts an epoch.
    """

    def __init__(self, dataset: MemmapDataset, batch_size: int, rank: int = 0, world_size: int = 1,
                 device: str | torch.device = "cpu"):
        self.data, self.B, self.T = dataset, batch_size, dataset.seq_len
        self.rank, self.world_size, self.device = rank, world_size, torch.device(device)
        self.round = batch_size * self.T * world_size
        if all(len(s) < self.round + 1 for s in dataset.shards):
            raise ValueError(f"every shard is shorter than one round of {self.round + 1} tokens")
        self.reset()

    def reset(self) -> None:
        self.shard, self.pos, self.epoch = 0, 0, 0

    def batches_per_epoch(self) -> int:
        return sum((len(s) - 1) // self.round for s in self.data.shards)

    def next_batch(self) -> tuple[Tensor, Tensor]:
        while self.pos + self.round + 1 > len(self.data.shards[self.shard]):
            self.shard, self.pos = self.shard + 1, 0
            if self.shard == len(self.data.shards):
                self.shard, self.epoch = 0, self.epoch + 1
        n = self.B * self.T
        x, y = self.data.window(self.shard, self.pos + self.rank * n, n)
        self.pos += self.round
        pin = self.device.type == "cuda"
        return (x.view(self.B, self.T).to(self.device, non_blocking=pin),
                y.view(self.B, self.T).to(self.device, non_blocking=pin))

    def state_dict(self) -> dict:
        return {"shard": self.shard, "pos": self.pos, "epoch": self.epoch}

    def load_state_dict(self, state: dict) -> None:
        self.shard, self.pos, self.epoch = state["shard"], state["pos"], state["epoch"]
