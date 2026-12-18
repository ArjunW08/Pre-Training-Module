"""Entry point: tokenize and shard a dataset.

  python scripts/prepare_data.py data/tinystories --hf roneneldan/TinyStories --max-docs 300000
  python scripts/prepare_data.py data/fineweb_edu --hf HuggingFaceFW/fineweb-edu --hf-config sample-10BT
  python scripts/prepare_data.py data/edu4/oxtract --jsonl '/path/to/shards/*/oxtract.jsonl.zst'

--jsonl reads .jsonl or .jsonl.zst files (one JSON object per line), in sorted
order. Shard 0 is the validation split: --val-tokens long (default: one full
shard). The output is described in src/ptm/data/preprocess.py.
"""

import argparse
import glob
import io
import itertools
import json
import os
import sys

from ptm.data.preprocess import write_shards


def jsonl_texts(pattern: str, field: str):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no files match {pattern}")
    for path in files:
        with open(path, "rb") as raw:
            if path.endswith(".zst"):
                import zstandard

                raw = zstandard.ZstdDecompressor().stream_reader(raw)
            for line in io.TextIOWrapper(raw, encoding="utf-8"):
                yield json.loads(line)[field]


def hf_texts(name: str, config: str | None, split: str, field: str):
    from datasets import load_dataset

    for row in load_dataset(name, config, split=split, streaming=True):
        yield row[field]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hf", help="Hugging Face dataset name (streamed)")
    source.add_argument("--jsonl", help="glob of .jsonl or .jsonl.zst files")
    parser.add_argument("--hf-config")
    parser.add_argument("--split", default="train")
    parser.add_argument("--field", default="text")
    parser.add_argument("--max-docs", type=int)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-tokens", type=int, help="length of the validation shard 0")
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    args = parser.parse_args()

    if args.hf:
        texts, source = hf_texts(args.hf, args.hf_config, args.split, args.field), args.hf
    else:
        texts, source = jsonl_texts(args.jsonl, args.field), args.jsonl
    if args.max_docs:
        texts = itertools.islice(texts, args.max_docs)
    meta = write_shards(texts, args.out, args.tokenizer, args.shard_tokens, args.val_tokens,
                        args.processes, source)
    print(f"{meta['documents']:,} documents, {meta['tokens']:,} tokens in {len(meta['shards'])} shards",
          flush=True)
    if args.hf and args.max_docs:
        # A stopped Hugging Face stream can keep the process waiting on the
        # network after the last document; everything is written, so leave now.
        os._exit(0)


if __name__ == "__main__":
    main()
