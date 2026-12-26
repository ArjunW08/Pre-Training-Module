"""Entry point: tokenize several raw-text datasets and push each to its own folder of one dataset repo.

  python scripts/prepare_many.py --tokens hf://datasets/OWNER/TOKENS \\
      --text justext=hf://datasets/OWNER/TEXT_REPO/justext.jsonl.zst \\
      --text oxtract='/data/raw/oxtract/*.jsonl.zst' [--val-tokens 10000000] [--data-dir data/hub]

Each --text NAME=SOURCE runs scripts/prepare_data.py DATA_DIR/NAME --files SOURCE
--push-to TOKENS/NAME in a child process, one after another. scripts/train_many.py
then trains one model per NAME. A dataset already on the Hub is skipped, so after an
interruption run the same command again. A failed dataset does not stop the others;
the exit code is non-zero if any failed.

The local shards are kept in DATA_DIR/NAME, where scripts/train_many.py (with the same
--data-dir) finds them and skips the download; it deletes them once that run has
finished. --delete-local deletes them right after the push instead.
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

from ptm import hub
from ptm.utils.process import run_child

PREPARE = str(Path(__file__).with_name("prepare_data.py"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--tokens", required=True, help="hf://datasets/OWNER/NAME to hold one folder per dataset")
    parser.add_argument("--text", action="append", required=True, metavar="NAME=SOURCE",
                        help="a dataset: its name and raw text (hf:// file, folder or glob, or a local glob)")
    parser.add_argument("--data-dir", default="data/hub", help="local output, one folder per dataset")
    parser.add_argument("--field", default="text", help="JSON key or parquet column holding the text")
    parser.add_argument("--val-tokens", type=int, default=10_000_000, help="length of each validation shard")
    parser.add_argument("--processes", type=int, help="tokenizer processes (default: all CPUs)")
    parser.add_argument("--delete-local", action="store_true", help="delete local shards after each push")
    args = parser.parse_args()

    datasets = {}
    for item in args.text:
        name, sep, source = item.partition("=")
        if not sep or not source or not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            parser.error(f"--text {item!r}: expected NAME=SOURCE, NAME of letters, digits, '.', '_', '-'")
        if name in datasets:
            parser.error(f"--text: {name} is given twice")
        datasets[name] = source
    hub.parse(args.tokens)
    try:
        user = hub.check_write_access(args.tokens)
    except PermissionError as error:
        sys.exit(str(error))
    print(f"Hugging Face: writing as {user}")

    status = {}
    for name, source in datasets.items():
        print(f"\n===== {name}: {source} -> {args.tokens}/{name} =====", flush=True)
        out = Path(args.data_dir) / name
        cmd = [sys.executable, PREPARE, str(out), "--files", source, "--field", args.field,
               "--val-tokens", str(args.val_tokens), "--push-to", f"{args.tokens}/{name}"]
        if args.processes:
            cmd += ["--processes", str(args.processes)]
        try:
            code = run_child(cmd)
        except KeyboardInterrupt:
            sys.exit(f"\n{name}: stopped by you. Run the same command again; finished datasets are skipped.")
        status[name] = "on the Hub" if code == 0 else f"FAILED (exit code {code})"
        if code == 0 and args.delete_local:
            shutil.rmtree(out, ignore_errors=True)
    print("\n" + "\n".join(f"{name:14} {state}" for name, state in status.items()))
    if any(state.startswith("FAILED") for state in status.values()):
        sys.exit("some datasets failed; read their messages above, then run the same command again")


if __name__ == "__main__":
    main()
