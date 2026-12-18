"""Raw text -> tokenized, packed binary shards.

A dataset folder holds shard_000000.bin, shard_000001.bin, ... (uint16 token
ids, read with np.memmap) and meta.json. Every document starts with the
end-of-text token. Shard 0 is the validation split; the rest is training.
A document may continue from one shard into the next.
"""

import json
import multiprocessing
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ptm.data.tokenizers.tiktoken_wrapper import TiktokenTokenizer

TOKENIZER: TiktokenTokenizer | None = None  # one per worker process


def _start_worker(name: str) -> None:
    global TOKENIZER
    TOKENIZER = TiktokenTokenizer(name)


def _encode(text: str) -> np.ndarray:
    return np.array([TOKENIZER.eot, *TOKENIZER.encode(text)], dtype=np.uint16)


def write_shards(texts: Iterable[str], out_dir: str | Path, tokenizer: str = "gpt2",
                 shard_tokens: int = 100_000_000, val_tokens: int | None = None,
                 processes: int | None = None, source: str = "") -> dict:
    """Tokenize texts into out_dir; returns the meta.json contents."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if TiktokenTokenizer(tokenizer).vocab_size > 2**16:
        raise ValueError(f"{tokenizer} has more than 65,536 tokens; uint16 shards cannot hold it")
    shards, documents = [], 0
    buffer = np.empty(val_tokens or shard_tokens, dtype=np.uint16)
    filled = 0

    def flush():
        nonlocal buffer, filled
        path = out / f"shard_{len(shards):06d}.bin"
        buffer[:filled].tofile(path)
        shards.append({"file": path.name, "tokens": int(filled)})
        print(f"{path.name}: {filled:,} tokens ({documents:,} documents so far)", flush=True)
        buffer, filled = np.empty(shard_tokens, dtype=np.uint16), 0

    with multiprocessing.Pool(processes, initializer=_start_worker, initargs=(tokenizer,)) as pool:
        for tokens in pool.imap(_encode, texts, chunksize=16):
            documents += 1
            while len(tokens):
                take = min(len(tokens), len(buffer) - filled)
                buffer[filled:filled + take] = tokens[:take]
                filled, tokens = filled + take, tokens[take:]
                if filled == len(buffer):
                    flush()
    if filled:
        flush()
    meta = {"tokenizer": tokenizer, "eot": TiktokenTokenizer(tokenizer).eot, "source": source,
            "documents": documents, "tokens": sum(s["tokens"] for s in shards),
            "val_shards": 1, "shards": shards}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta
