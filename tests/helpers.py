"""Tiny configs and synthetic token shards for training tests."""

import json

import numpy as np

from ptm.config import load_config


def synthetic_data(path, vocab=128, shard_tokens=(4000, 20000, 20000), seed=0):
    """Shards of a repeating pattern with noise, so a tiny model can learn it."""
    rng = np.random.default_rng(seed)
    path.mkdir(parents=True, exist_ok=True)
    shards = []
    for i, n in enumerate(shard_tokens):
        tokens = (np.arange(n) * 7 % vocab).astype(np.uint16)
        noise = rng.random(n) < 0.1
        tokens[noise] = rng.integers(0, vocab, noise.sum())
        tokens.tofile(path / f"shard_{i:06d}.bin")
        shards.append({"file": f"shard_{i:06d}.bin", "tokens": n})
    (path / "meta.json").write_text(json.dumps({"tokenizer": None, "val_shards": 1, "shards": shards}))
    return path


TINY = ["model.vocab_size=128", "model.block_size=32", "model.d_model=32", "model.n_layers=2",
        "model.attention.n_heads=2", "data.micro_batch_size=4", "train.tokens_per_step=256", "train.device=cpu",
        "train.compile=false", "train.eval_every=0", "train.sample_every=0", "train.log_every=1",
        "schedule.warmup_steps=2"]


def tiny_config(data, out_dir, *overrides):
    return load_config("configs/experiments/gpt2_tinystories.yaml",
                       [f"data.path={data}", f"train.out_dir={out_dir}", *TINY, *overrides])
