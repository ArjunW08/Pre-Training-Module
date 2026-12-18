"""Memory-mapped token shard dataset."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


class MemmapDataset:
    """uint16 token shards read with np.memmap, as (x, y) windows where y is x shifted by one."""

    def __init__(self, files: Sequence[str | Path], seq_len: int):
        if not files:
            raise ValueError("no shard files")
        self.files, self.seq_len = [Path(f) for f in files], seq_len
        self.shards = [np.memmap(f, dtype=np.uint16, mode="r") for f in self.files]

    def window(self, shard: int, start: int, n: int) -> tuple[Tensor, Tensor]:
        """n inputs from position start of a shard, and the n tokens that follow each."""
        buf = torch.from_numpy(self.shards[shard][start:start + n + 1].astype(np.int64))
        return buf[:-1], buf[1:]

    def __len__(self) -> int:
        return sum((len(s) - 1) // self.seq_len for s in self.shards)

    def __getitem__(self, i: int) -> tuple[Tensor, Tensor]:
        for shard, tokens in enumerate(self.shards):
            count = (len(tokens) - 1) // self.seq_len
            if i < count:
                return self.window(shard, i * self.seq_len, self.seq_len)
            i -= count
        raise IndexError("window index out of range")


def load_splits(path: str | Path, seq_len: int) -> tuple[MemmapDataset, MemmapDataset, dict]:
    """The training and validation datasets of a folder written by preprocess.write_shards."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    files = [path / s["file"] for s in meta["shards"]]
    n = meta["val_shards"]
    return MemmapDataset(files[n:], seq_len), MemmapDataset(files[:n], seq_len), meta
