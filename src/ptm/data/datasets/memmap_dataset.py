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


def verify_dataset(path: str | Path, split: str = "all") -> dict:
    """meta.json of a shard folder, after checking that each shard file holds its tokens.

    split "val" checks only the validation shards. Raises FileNotFoundError or ValueError,
    naming the file, when the folder is incomplete (for example an interrupted copy).
    """
    path = Path(path)
    if not (path / "meta.json").exists():
        raise FileNotFoundError(f"{path / 'meta.json'} does not exist; prepare the data with "
                                f"scripts/prepare_data.py (or set data.hub to download it)")
    meta = json.loads((path / "meta.json").read_text())
    shards = meta["shards"] if split == "all" else meta["shards"][:meta["val_shards"]]
    for s in shards:
        file = path / s["file"]
        size = file.stat().st_size if file.exists() else None
        if size != 2 * s["tokens"]:
            raise ValueError(f"{file} has {size} bytes, expected {2 * s['tokens']:,} "
                             f"({s['tokens']:,} uint16 tokens); the folder is incomplete")
    return meta


def is_complete(path: str | Path, split: str = "all") -> bool:
    try:
        verify_dataset(path, split)
    except (OSError, ValueError, KeyError):
        return False
    return True


def load_splits(path: str | Path, seq_len: int) -> tuple[MemmapDataset, MemmapDataset, dict]:
    """The training and validation datasets of a folder written by preprocess.write_shards."""
    path = Path(path)
    meta = verify_dataset(path)
    files = [path / s["file"] for s in meta["shards"]]
    n = meta["val_shards"]
    if len(files) <= n:
        raise ValueError(f"{path} has no training shards, only {n} validation shard(s)")
    return MemmapDataset(files[n:], seq_len), MemmapDataset(files[:n], seq_len), meta


def load_val(path: str | Path, seq_len: int) -> tuple[MemmapDataset, dict]:
    """Only the validation dataset (the training shards need not be present)."""
    path = Path(path)
    meta = verify_dataset(path, "val")
    return MemmapDataset([path / s["file"] for s in meta["shards"][:meta["val_shards"]]], seq_len), meta
