"""Shard writing, the memmap dataset and the loader."""

import numpy as np
import pytest

from ptm.data.datasets.memmap_dataset import MemmapDataset, is_complete, load_splits, load_val
from ptm.data.loader import ShardLoader
from ptm.data.preprocess import write_shards
from ptm.data.tokenizers.tiktoken_wrapper import TiktokenTokenizer


def test_write_shards(tmp_path):
    texts = [f"Story number {i}. " * 20 for i in range(50)]
    meta = write_shards(texts, tmp_path, shard_tokens=2000, val_tokens=500, processes=2)
    tok = TiktokenTokenizer()
    expected = sum(len(tok.encode(t)) + 1 for t in texts)
    assert meta["documents"] == 50 and meta["tokens"] == expected
    assert meta["shards"][0]["tokens"] == 500
    tokens = np.concatenate([np.fromfile(tmp_path / s["file"], dtype=np.uint16) for s in meta["shards"]])
    assert (tokens == tok.eot).sum() == 50 and tokens[0] == tok.eot
    assert tok.decode(tokens[1:1 + len(tok.encode(texts[0]))].tolist()) == texts[0]

    train, val, _ = load_splits(tmp_path, seq_len=16)
    assert len(val.shards) == 1 and len(train.shards) == len(meta["shards"]) - 1


def shards(tmp_path, lengths):
    files, start = [], 0
    for i, n in enumerate(lengths):
        path = tmp_path / f"s{i}.bin"
        np.arange(start, start + n, dtype=np.uint16).tofile(path)
        files.append(path)
        start += n
    return files


def test_dataset_windows_are_shifted(tmp_path):
    data = MemmapDataset(shards(tmp_path, [33, 20]), seq_len=8)
    assert len(data) == 4 + 2
    x, y = data[5]
    assert x.tolist() == list(range(41, 49)) and y.tolist() == list(range(42, 50))


def test_loader_ranks_take_disjoint_slices_and_wrap(tmp_path):
    data = MemmapDataset(shards(tmp_path, [100, 70]), seq_len=4)
    loaders = [ShardLoader(data, batch_size=2, rank=r, world_size=2) for r in range(2)]
    assert loaders[0].batches_per_epoch() == 6 + 4
    first = [loader.next_batch()[0] for loader in loaders]
    assert first[0].flatten().tolist() == list(range(8))
    assert first[1].flatten().tolist() == list(range(8, 16))
    for _ in range(9):
        for loader in loaders:
            loader.next_batch()
    assert loaders[0].epoch == 0 and loaders[0].shard == 1
    x, _ = loaders[0].next_batch()
    assert loaders[0].epoch == 1 and x[0].tolist() == [0, 1, 2, 3]


def test_loader_resumes_from_state(tmp_path):
    data = MemmapDataset(shards(tmp_path, [200]), seq_len=4)
    a, b = ShardLoader(data, 2), ShardLoader(data, 2)
    for _ in range(3):
        a.next_batch()
    b.load_state_dict(a.state_dict())
    assert a.next_batch()[0].tolist() == b.next_batch()[0].tolist()


def test_loader_rejects_tiny_shards(tmp_path):
    with pytest.raises(ValueError, match="shorter than one round"):
        ShardLoader(MemmapDataset(shards(tmp_path, [10]), seq_len=8), batch_size=2)


def test_write_shards_is_all_or_nothing(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="not enough"):
        write_shards(["tiny"] * 3, out, val_tokens=1000, processes=1)
    assert not out.exists() and not (tmp_path / "out.partial").exists()

    (tmp_path / "out.partial").mkdir()  # left by an interrupted run
    (tmp_path / "out.partial" / "junk").write_text("x")
    write_shards(["Story. " * 50] * 20, out, shard_tokens=200, val_tokens=100, processes=1)
    assert not (tmp_path / "out.partial").exists() and (out / "meta.json").exists()
    with pytest.raises(FileExistsError):
        write_shards(["Story. " * 50] * 20, out, shard_tokens=200, val_tokens=100, processes=1)


def test_verify_detects_incomplete_folders(tmp_path):
    write_shards(["Story. " * 50] * 20, tmp_path / "d", shard_tokens=200, val_tokens=100, processes=1)
    assert is_complete(tmp_path / "d")
    last = max((tmp_path / "d").glob("shard_*.bin"))
    last.write_bytes(last.read_bytes()[:-2])
    assert not is_complete(tmp_path / "d") and is_complete(tmp_path / "d", "val")
    with pytest.raises(ValueError, match="incomplete"):
        load_splits(tmp_path / "d", seq_len=8)
    val, _ = load_val(tmp_path / "d", seq_len=8)
    assert len(val.shards) == 1
    assert not is_complete(tmp_path / "missing")
