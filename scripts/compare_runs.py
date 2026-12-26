"""Entry point: progress and results of the runs of scripts/train_many.py, read from the Hub.

  python scripts/compare_runs.py --tokens hf://datasets/OWNER/TOKENS \\
      --results 'hf://OWNER/gpt2-124m-{name}' --runs justext resiliparse trafilatura oxtract \\
      [--plot curves.png] [--cross-eval [--csv cross_eval.csv]]

Prints each run's step, latest training and validation loss and whether it has
finished; works while runs are in progress. --plot saves the loss curves (needs
matplotlib). --cross-eval (GPU recommended, about 10 minutes for four runs) evaluates
every finished model on every dataset's validation shard: each run's own validation
loss is measured on its own data, so only this table compares the models on equal terms.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from ptm import hub

EVALUATE = str(Path(__file__).with_name("evaluate.py"))


def read_log(repo: str) -> list[dict]:
    if not hub.file_exists(repo, "log.jsonl"):
        return []
    hp, api = hub.parse(repo), hub.client()
    path = hub.retry(lambda: api.hf_hub_download(hp.repo_id, hp.file("log.jsonl"), repo_type=hp.repo_type),
                     f"downloading the log of {repo}")
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def progress(args) -> dict[str, list[dict]]:
    logs = {}
    print(f"{'run':14} {'status':12} {'step':>15} {'train loss':>10} {'val loss':>9}  repo")
    for name in args.runs:
        repo = args.results.format(name=name)
        log = read_log(repo)
        logs[name] = log
        summary = hub.read_json(repo, "summary.json") or {}
        saved = (hub.read_json(repo, "latest.json") or {}).get("step") if log else None
        train = [r for r in log if "loss" in r]
        val = [r for r in log if "val_loss" in r]
        status = "finished" if summary.get("finished") else "in progress" if log else "not started"
        steps = summary.get("steps")
        step = saved if saved is not None else summary.get("step")
        where = f"{step:,}" if step is not None else "-"
        if steps:
            where += f"/{steps:,}"
        print(f"{name:14} {status:12} {where:>15} "
              f"{train[-1]['loss'] if train else float('nan'):10.3f} "
              f"{val[-1]['val_loss'] if val else float('nan'):9.3f}  {repo}")
    print("step: the last checkpoint pushed; the losses are the last logged values")
    return logs


def plot(logs: dict[str, list[dict]], path: str) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("no plot: pip install matplotlib")
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    for name, log in logs.items():
        train = [(r["step"], r["loss"]) for r in log if "loss" in r]
        val = [(r["step"], r["val_loss"]) for r in log if "val_loss" in r]
        if train:
            ax1.plot(*zip(*train), label=name, lw=0.8)
        if val:
            ax2.plot(*zip(*val), label=name, marker=".")
    for ax, title in ((ax1, "training loss"), (ax2, "validation loss (each on its own data)")):
        ax.set(title=title, xlabel="step")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    ax1.set_ylim(top=6)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"loss curves saved to {path}")


def cross_eval(args) -> None:
    models = [n for n in args.runs if hub.run_finished(args.results.format(name=n))]
    skipped = [n for n in args.runs if n not in models]
    if skipped:
        print(f"not finished, left out: {', '.join(skipped)}")
    if not models:
        return
    table = {}
    for model in models:
        for data in args.runs:
            print(f"evaluating {model} on {data}", flush=True)
            out = subprocess.run([sys.executable, EVALUATE, args.results.format(name=model), f"{args.tokens}/{data}",
                                  "--batch-size", str(args.batch_size), "--data-dir", args.data_dir],
                                 capture_output=True, text=True, check=False)
            if out.returncode:
                print(out.stderr[-3000:])
                sys.exit(f"evaluating {model} on {data} failed")
            table[model, data] = json.loads(out.stdout.strip().splitlines()[-1])["loss"]
    print("\nvalidation loss (rows: trained on; columns: evaluated on)")
    print(f"{'':14}" + "".join(f"{d:>13}" for d in args.runs))
    for model in models:
        print(f"{model:14}" + "".join(f"{table[model, d]:13.4f}" for d in args.runs))
    if args.csv:
        rows = ["trained_on," + ",".join(args.runs)]
        rows += [model + "," + ",".join(str(table[model, d]) for d in args.runs) for model in models]
        Path(args.csv).write_text("\n".join(rows) + "\n")
        print(f"saved to {args.csv}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("--tokens", required=True, help="hf://datasets/OWNER/NAME holding one folder per run")
    parser.add_argument("--results", required=True, help="results repo per run, with {name}")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--plot", metavar="PNG", help="save the loss curves to this file")
    parser.add_argument("--cross-eval", action="store_true", help="every finished model on every dataset")
    parser.add_argument("--csv", help="with --cross-eval: also save the table here")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--data-dir", default="data/eval", help="where validation shards are downloaded")
    args = parser.parse_args()
    if "{name}" not in args.results:
        parser.error("--results must contain {name}")

    logs = progress(args)
    if args.plot:
        plot(logs, args.plot)
    if args.cross_eval:
        cross_eval(args)


if __name__ == "__main__":
    main()
