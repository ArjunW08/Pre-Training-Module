"""Entry point: train one model per dataset, one after another, resumable across machines.

  python scripts/train_many.py configs/experiments/gpt2_124m_pretrain.yaml \\
      --tokens hf://datasets/OWNER/TOKENS --results 'hf://OWNER/gpt2-124m-{name}' \\
      --runs justext resiliparse trafilatura oxtract [--session-hours 10] [key=value ...]

For each name it skips the run when the results repo (RESULTS with {name} filled in)
holds a finished run. Otherwise it trains EXPERIMENT on TOKENS/<name> in a fresh
process, pushing every checkpoint to the results repo and resuming from it when it
already has one. After a disconnect, run the same command again: finished runs are
skipped and the interrupted one resumes. Each dataset's token shards are deleted
locally once its run has finished (--keep-data keeps them).

key=value overrides apply to every run. Keep them the same until a run finishes:
resuming with another max_steps or schedule changes its learning-rate curve.

--plan trains a few steps on the first unfinished dataset to measure throughput,
prints the steps, hours and (with --units-per-hour) compute units each run needs,
and exits without touching the results repos.
"""

import argparse
import json
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ptm import hub
from ptm.config import load_config

TRAIN = str(Path(__file__).with_name("train.py"))


def _die_with_parent() -> None:
    """In the child: get SIGTERM when this process dies, even by SIGKILL (Linux only)."""
    import ctypes

    try:
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG
    except (OSError, AttributeError):  # a safety net only; never block training over it
        pass


def train(experiment: str, overrides: list[str], nproc: int) -> int:
    """Run scripts/train.py in a child process; returns its exit code.

    The child never outlives this process, so a killed notebook cell cannot leave a
    training process holding the GPU.
    """
    launcher = ([sys.executable] if nproc == 1 else
                ["torchrun", "--standalone", f"--nproc_per_node={nproc}"])
    proc = subprocess.Popen([*launcher, TRAIN, experiment, *overrides],
                            preexec_fn=_die_with_parent if sys.platform == "linux" else None)  # noqa: PLW1509  (no threads here)
    try:
        return proc.wait()
    except KeyboardInterrupt:  # stop the child too, so it does not keep the GPU
        proc.send_signal(signal.SIGINT)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        raise


def run_overrides(args, name: str, out_dir: Path) -> list[str]:
    return [f"data.path={Path(args.data_dir) / name}", f"data.hub={args.tokens}/{name}",
            f"train.out_dir={out_dir}"]


def plan(args, overrides: list[str]) -> None:
    metas = {name: hub.read_json(f"{args.tokens}/{name}", "meta.json") for name in args.runs}
    missing = [n for n, m in metas.items() if m is None]
    if missing:
        sys.exit(f"no token shards on the Hub for {missing}; prepare them first (notebooks/colab_prepare.ipynb)")
    cfg = load_config(args.experiment, overrides)
    pending = [n for n in args.runs if not hub.run_finished(args.results.format(name=n))]
    if not pending:
        print("every run is finished")
        return

    bench = Path(args.runs_dir) / ".benchmark"
    shutil.rmtree(bench, ignore_errors=True)
    steps = args.plan_steps
    print(f"measuring throughput: {steps} steps on {pending[0]}", flush=True)
    code = train(args.experiment, [*run_overrides(args, pending[0], bench), *overrides, f"train.max_steps={steps}",
                                   "train.eval_every=0", "train.ckpt_every=0", "train.sample_every=0",
                                   "train.resume=false", "train.max_hours=0", "train.log_every=5"], args.nproc)
    if code:
        sys.exit(f"the benchmark failed with exit code {code}")
    log = [json.loads(line) for line in (bench / "log.jsonl").read_text().splitlines()]
    rate = statistics.median(r["tokens_per_sec"] for r in log if "tokens_per_sec" in r and r["step"] >= steps // 2)
    shutil.rmtree(bench, ignore_errors=True)

    tps, overhead = cfg.train.tokens_per_step, 1.05  # evaluation, checkpoints, compilation
    print(f"\n{rate:,.0f} tokens/s ({rate * 3600 / 1e9:.2f}B tokens per hour)\n")
    print(f"{'run':14} {'status':9} {'train tokens':>13} {'steps':>7} {'hours':>6}"
          + (f" {'units':>6}" if args.units_per_hour else ""))
    total = 0.0
    for name in args.runs:
        meta = metas[name]
        train_tokens = sum(s["tokens"] for s in meta["shards"][meta["val_shards"]:])
        n = cfg.train.max_steps if cfg.train.max_steps > 0 else train_tokens // tps
        done = name not in pending
        hours = 0.0 if done else n * tps / rate / 3600 * overhead
        total += hours
        print(f"{name:14} {'finished' if done else 'to do':9} {train_tokens / 1e9:12.2f}B {n:7,} {hours:6.1f}"
              + (f" {hours * args.units_per_hour:6.0f}" if args.units_per_hour else ""))
    print(f"\ntotal still to do: {total:.1f} hours"
          + (f", about {total * args.units_per_hour:.0f} compute units" if args.units_per_hour else ""))
    if args.units_per_hour and args.budget_units and pending:
        hours = args.budget_units / args.units_per_hour / overhead
        per_run = int(hours * 3600 * rate / tps / len(pending))
        print(f"a budget of {args.budget_units:.0f} units buys about {hours:.1f} training hours: "
              f"train.max_steps={per_run:,} per run ({per_run * tps / 1e9:.2f}B tokens) for the "
              f"{len(pending)} unfinished runs")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--tokens", required=True, help="hf://datasets/OWNER/NAME holding one folder per run")
    parser.add_argument("--results", required=True, help="results repo per run, with {name}: hf://OWNER/x-{name}")
    parser.add_argument("--runs", nargs="+", required=True, help="dataset folder names, in training order")
    parser.add_argument("--session-hours", type=float, default=0, help="stop (after saving) once this "
                        "session has trained this long; run the command again to continue")
    parser.add_argument("--data-dir", default="data/hub", help="where token shards are downloaded")
    parser.add_argument("--runs-dir", default="runs", help="local run folders")
    parser.add_argument("--keep-data", action="store_true", help="keep each dataset's shards after its run")
    parser.add_argument("--nproc", type=int, default=1, help="GPUs on this machine (torchrun when > 1)")
    parser.add_argument("--plan", action="store_true", help="estimate the time per run and exit")
    parser.add_argument("--plan-steps", type=int, default=30)
    parser.add_argument("--units-per-hour", type=float, default=0, help="for --plan: compute units per GPU hour")
    parser.add_argument("--budget-units", type=float, default=0, help="for --plan: units you can spend")
    args, overrides = parser.parse_known_args()

    bad = [o for o in overrides if "=" not in o or o.startswith("-")]
    if bad:
        parser.error(f"unrecognized arguments: {bad} (overrides look like train.max_steps=2000)")
    if "{name}" not in args.results:
        parser.error("--results must contain {name}, so each run gets its own repo")
    for value in (args.tokens, args.results.format(name="x")):
        hub.parse(value)
    for name in args.runs:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", name):
            parser.error(f"run name {name!r} may only contain letters, digits, '.', '_' and '-'")
    if args.plan:
        plan(args, overrides)
        return

    start, status = time.monotonic(), {}
    for name in args.runs:
        repo = args.results.format(name=name)
        if hub.run_finished(repo):
            status[name] = "finished"
            continue
        extra = []
        if args.session_hours:
            left = args.session_hours - (time.monotonic() - start) / 3600
            if left < 0.05:
                print(f"--session-hours {args.session_hours} used up; run the same command again to continue")
                break
            extra.append(f"train.max_hours={left:.3f}")
        print(f"\n===== {name}: training, pushing to {repo} =====", flush=True)
        code = train(args.experiment, [*run_overrides(args, name, Path(args.runs_dir) / name), f"train.hub={repo}",
                                       *overrides, *extra], args.nproc)
        if code:
            sys.exit(f"{name}: training failed with exit code {code}. Fix the cause and run the same command "
                     f"again; it resumes from the last checkpoint pushed to {repo}.")
        if not hub.run_finished(repo):
            status[name] = "stopped"
            print(f"{name}: stopped before the end; run the same command again to continue")
            break
        status[name] = "finished"
        if not args.keep_data:
            shutil.rmtree(Path(args.data_dir) / name, ignore_errors=True)
    print("\n" + "\n".join(f"{name:14} {status.get(name, 'not started')}  {args.results.format(name=name)}"
                           for name in args.runs))


if __name__ == "__main__":
    main()
