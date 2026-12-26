"""Entry point: tokenize raw text into GPT-2 token shards, and optionally push them to the Hub.

  # local files (globs allowed; .jsonl, .parquet or .txt, optionally .zst/.gz)
  python scripts/prepare_data.py data/edu4/oxtract --files '/path/to/shards/*/oxtract.jsonl.zst'
  # files in a Hugging Face dataset repo, pushed as token shards to another one
  python scripts/prepare_data.py data/edu4/oxtract \\
      --files hf://datasets/OWNER/TEXT_REPO/oxtract.jsonl.zst \\
      --push-to hf://datasets/OWNER/TOKENS_REPO/oxtract --val-tokens 10000000
  # a Hugging Face dataset, streamed
  python scripts/prepare_data.py data/fineweb_edu --hf HuggingFaceFW/fineweb-edu --hf-config sample-10BT

Safe to run again after an interruption: it skips a dataset already on the Hub
(--push-to), reuses a complete local output, resumes interrupted downloads, and
never leaves a half-written output folder (see src/ptm/data/preprocess.py).
Shard 0 is the validation split (--val-tokens long; default one full shard).
"""

import argparse
import glob
import itertools
import os
import shutil
import sys
from pathlib import Path

from ptm import hub
from ptm.data.datasets.memmap_dataset import is_complete, verify_dataset
from ptm.data.preprocess import write_shards
from ptm.data.sources import SourceStats, is_supported, read_documents


def hf_texts(name: str, config: str | None, split: str, field: str):
    from datasets import load_dataset

    for row in load_dataset(name, config, split=split, streaming=True):
        yield row[field]


def input_files(patterns: list[str], download_dir: Path) -> tuple[list[Path], list[Path]]:
    """Local paths for --files patterns; also returns the ones this call downloaded."""
    files, downloaded = [], []
    for pattern in patterns:
        if hub.is_hub(pattern):
            paths = hub.download_files(pattern, download_dir)
            downloaded += paths
        else:
            paths = [Path(p) for p in sorted(glob.glob(os.path.expanduser(pattern)))]
            if not paths:
                sys.exit(f"no files match {pattern}")
        unsupported = [p for p in paths if not is_supported(p)]
        if unsupported:
            sys.exit(f"unsupported files (need .jsonl, .parquet or .txt, optionally .zst/.gz): {unsupported[:5]}")
        files += paths
    return files, downloaded


def check_skipped(meta: dict, limit: float) -> None:
    skipped, documents = meta.get("skipped", 0), meta["documents"]
    fraction = skipped / max(skipped + documents, 1)
    if skipped:
        print(f"skipped {skipped:,} unusable records ({fraction:.3%})", flush=True)
    if fraction > limit:
        sys.exit(f"{fraction:.2%} of the records were unusable (limit --max-skipped {limit:.2%}); check --field "
                 f"and the input files")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("out", help="local output folder")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--files", "--jsonl", action="append", metavar="GLOB_OR_HF_URI",
                        help="local glob or hf://datasets/OWNER/NAME/PATH (a file, folder or glob); repeatable")
    source.add_argument("--hf", help="Hugging Face dataset name, streamed with the datasets library")
    parser.add_argument("--hf-config")
    parser.add_argument("--split", default="train")
    parser.add_argument("--field", default="text", help="JSON key or parquet column holding the text")
    parser.add_argument("--max-docs", type=int)
    parser.add_argument("--tokenizer", default="gpt2")
    parser.add_argument("--shard-tokens", type=int, default=100_000_000)
    parser.add_argument("--val-tokens", type=int, help="length of the validation shard 0")
    parser.add_argument("--processes", type=int, default=os.cpu_count())
    parser.add_argument("--push-to", metavar="HF_URI", help="hf://datasets/OWNER/NAME/FOLDER for the shards")
    parser.add_argument("--download-dir", help="where hf:// input files go (default: next to OUT)")
    parser.add_argument("--keep-downloads", action="store_true", help="keep downloaded input files")
    parser.add_argument("--max-skipped", type=float, default=0.01,
                        help="fail when more than this fraction of the records is unusable (default 0.01)")
    parser.add_argument("--overwrite", action="store_true", help="redo the dataset even if it exists")
    args = parser.parse_args()
    out = Path(args.out)

    if args.push_to:
        try:
            hub.check_write_access(args.push_to)  # before hours of tokenizing, not after
        except PermissionError as error:
            sys.exit(str(error))
        if not args.overwrite and hub.file_exists(args.push_to, "meta.json"):
            print(f"{args.push_to} is already on the Hub; nothing to do (--overwrite redoes it)")
            return
    if args.overwrite:
        shutil.rmtree(out, ignore_errors=True)

    if is_complete(out):
        print(f"{out} is already prepared; reusing it")
        meta = verify_dataset(out)
    else:
        if out.exists() and any(out.iterdir()):
            sys.exit(f"{out} exists but is not a complete dataset; delete it or pass --overwrite")
        stats, downloaded = SourceStats(), []
        if args.files:
            files, downloaded = input_files(args.files, Path(args.download_dir or out.parent / ".downloads"))
            print(f"reading {len(files)} file(s): {', '.join(p.name for p in files[:5])}"
                  f"{' ...' if len(files) > 5 else ''}", flush=True)
            texts, source = read_documents(files, args.field, stats), " ".join(args.files)
        else:
            texts, source = hf_texts(args.hf, args.hf_config, args.split, args.field), args.hf
        if args.max_docs:
            texts = itertools.islice(texts, args.max_docs)
        meta = write_shards(texts, out, args.tokenizer, args.shard_tokens, args.val_tokens, args.processes,
                            source, extra_meta=lambda: {"skipped": stats.skipped})
        print(f"{meta['documents']:,} documents, {meta['tokens']:,} tokens in {len(meta['shards'])} shards",
              flush=True)
        if not args.keep_downloads:
            for path in downloaded:
                path.unlink(missing_ok=True)

    check_skipped(meta, args.max_skipped)
    if args.push_to:
        print(f"pushing {out} to {args.push_to}", flush=True)
        hub.push_dataset(out, args.push_to)
        print(f"pushed and checked {args.push_to}", flush=True)
    if args.hf and args.max_docs:
        # A stopped Hugging Face stream can keep the process waiting on the
        # network after the last document; everything is written, so leave now.
        sys.stdout.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
