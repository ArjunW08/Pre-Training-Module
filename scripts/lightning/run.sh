#!/usr/bin/env bash
# Run the pipeline from a terminal on a Lightning AI Studio (or any Linux machine).
#
#   bash scripts/lightning/run.sh setup      install the package, then run `check`
#   bash scripts/lightning/run.sh check      Hugging Face token, GPU, CPUs, disk, code version
#   bash scripts/lightning/run.sh prepare    tokenize every dataset and push it   (CPU machine)
#   bash scripts/lightning/run.sh plan       this GPU's speed, hours per run      (GPU machine)
#   bash scripts/lightning/run.sh train      train one model per dataset          (GPU machine)
#   bash scripts/lightning/run.sh status     is a job running, its last log lines, every run's progress
#   bash scripts/lightning/run.sh logs       follow the job's log (Ctrl-C stops following, not the job)
#   bash scripts/lightning/run.sh stop       stop the job; training saves and pushes first
#   bash scripts/lightning/run.sh results    progress plus loss curves in logs/curves.png
#   bash scripts/lightning/run.sh crosseval  every finished model on every dataset (after training)
#
# prepare, plan, train and crosseval run in the background, detached from the terminal:
# closing the browser tab or the terminal does not stop them, and their output goes to
# logs/<command>.log. One job at a time. Each is safe to start again after a restart of
# the Studio or a switch of machine: finished work is skipped, training resumes from
# its last checkpoint (the local one, or the Hub's when that is newer).
#
# Settings: scripts/lightning/edu4.env, or the file in $EXP.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
EXP=${EXP:-scripts/lightning/edu4.env}
# shellcheck source=edu4.env
source "$EXP"
PY=${PYTHON:-python}
LOGS=${LOGS:-logs}
DATA_DIR=${DATA_DIR:-data/hub}
RUNS_DIR=${RUNS_DIR:-runs}
PIDFILE=$LOGS/job.pid
mkdir -p "$LOGS"
export PYTHONUNBUFFERED=1

running() {  # the job of logs/job.pid is alive (after a restart that PID may be another process)
  [[ -f $PIDFILE ]] && ps -p "$(cat "$PIDFILE")" -o args= 2>/dev/null | grep -q "scripts/"
}

follow() {  # the log of the running job until it ends; Ctrl-C only stops following
  local log=$1
  if running; then
    echo "following $log (Ctrl-C stops following; the job goes on)"
    trap 'echo; echo "stopped following; the job goes on (bash $0 status)"; exit 0' INT
    tail -n 30 --pid="$(cat "$PIDFILE")" -f "$log" || true
    trap - INT
  else
    tail -n 30 "$log"
  fi
}

start() {  # NAME COMMAND...: run COMMAND detached, logging to logs/NAME.log
  local name=$1; shift
  if running; then
    echo "a job is already running (pid $(cat "$PIDFILE"), $(cat "$LOGS/job.name")): bash $0 status / stop" >&2
    exit 1
  fi
  local log=$LOGS/$name.log
  printf '\n===== %s  %s =====\n' "$(date -u '+%F %T UTC')" "$*" >> "$log"
  # Its own session (no terminal signals), immune to hangups. A script's background job
  # starts with SIGINT ignored; the Python step restores it, so `stop` (SIGINT) works.
  setsid nohup $PY -c 'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execvp(sys.argv[1], sys.argv[1:])' \
    "$@" >> "$log" 2>&1 < /dev/null &
  echo $! > "$PIDFILE"
  echo "$name" > "$LOGS/job.name"
  echo "started $name (pid $!), log: $log"
  sleep 1
  follow "$log"
}

run_args() {
  ARGS=(scripts/train_many.py "$EXPERIMENT" --tokens "$TOKENS" --results "$RESULTS" --runs "${RUNS[@]}"
        --data-dir "$DATA_DIR" --runs-dir "$RUNS_DIR" ${OVERRIDES[@]+"${OVERRIDES[@]}"})
}

cmd=${1:-help}
shift || true
case $cmd in
  setup)
    $PY -m pip install -q -e . matplotlib
    exec bash "$0" check
    ;;
  check)
    echo "code:   $(git log -1 --format='%h %s' 2>/dev/null || echo 'not a git checkout')"
    [[ -z $(git status --porcelain --untracked-files=no 2>/dev/null) ]] || echo "        (with local changes)"
    echo "CPUs:   $(nproc), memory: $(free -g 2>/dev/null | awk '/Mem:/ {print $2 " GiB"}')"
    echo "disk:   $(df -h . | awk 'NR==2 {print $4 " free of " $2}') in $ROOT"
    $PY - "$TOKENS" "$RESULTS" "${RUNS[@]}" <<'EOF'
import sys

import torch

from ptm import hub
from ptm.utils.dtype import bf16_supported

tokens, results, runs = sys.argv[1], sys.argv[2], sys.argv[3:]
if torch.cuda.is_available():
    name = torch.cuda.get_device_name()
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"GPU:    {torch.cuda.device_count()} x {name}, {memory:.0f} GiB, "
          + ("bfloat16: yes" if bf16_supported() else
             "bfloat16: NO, training would run in float32, several times slower: switch to an L4, A100 or H100"))
else:
    print("GPU:    none (fine for prepare; plan and train need a GPU machine)")
try:
    user = hub.check_write_access(tokens, *(results.format(name=n) for n in runs))
    print(f"token:  writes to the Hub as {user}")
except PermissionError as error:
    print(f"token:  PROBLEM: {error}")
    sys.exit(1)
EOF
    ;;
  prepare)
    TEXT_ARGS=()
    for item in "${TEXT[@]}"; do TEXT_ARGS+=(--text "$item"); done
    start prepare $PY scripts/prepare_many.py --tokens "$TOKENS" --data-dir "$DATA_DIR" --field "$FIELD" \
      --val-tokens "$VAL_TOKENS" "${TEXT_ARGS[@]}" "$@"
    ;;
  plan)
    run_args
    start plan $PY "${ARGS[@]}" --plan --units-per-hour "$UNITS_PER_HOUR" --budget-units "$BUDGET_UNITS" "$@"
    ;;
  train)
    run_args
    NPROC=${NPROC:-$($PY -c 'import torch; print(max(torch.cuda.device_count(), 1))')}
    start train $PY "${ARGS[@]}" --session-hours "$SESSION_HOURS" --nproc "$NPROC" "$@"
    ;;
  crosseval)
    start crosseval $PY scripts/compare_runs.py --tokens "$TOKENS" --results "$RESULTS" --runs "${RUNS[@]}" \
      --cross-eval --csv "$LOGS/cross_eval.csv" "$@"
    ;;
  results)
    $PY scripts/compare_runs.py --tokens "$TOKENS" --results "$RESULTS" --runs "${RUNS[@]}" \
      --plot "$LOGS/curves.png" "$@"
    ;;
  status)
    if running; then
      echo "running: $(cat "$LOGS/job.name") (pid $(cat "$PIDFILE"))"
    else
      echo "no job running"
    fi
    if [[ -f $LOGS/job.name ]]; then
      echo "--- last lines of $LOGS/$(cat "$LOGS/job.name").log ---"
      tail -n 8 "$LOGS/$(cat "$LOGS/job.name").log"
    fi
    echo "---"
    $PY scripts/compare_runs.py --tokens "$TOKENS" --results "$RESULTS" --runs "${RUNS[@]}"
    ;;
  logs)
    name=${1:-$(cat "$LOGS/job.name" 2>/dev/null || true)}
    [[ -n $name && -f $LOGS/$name.log ]] || { echo "no log yet" >&2; exit 1; }
    follow "$LOGS/$name.log"
    ;;
  stop)
    running || { echo "no job running"; exit 0; }
    pid=$(cat "$PIDFILE")
    echo "stopping $(cat "$LOGS/job.name") (pid $pid); training saves and pushes first, which can take a few minutes"
    kill -INT "$pid"
    for _ in $(seq 1 1800); do
      kill -0 "$pid" 2>/dev/null || { echo "stopped"; tail -n 5 "$LOGS/$(cat "$LOGS/job.name").log"; exit 0; }
      sleep 1
    done
    echo "still running after 30 minutes; 'kill -INT $pid' again stops it at once" >&2
    exit 1
    ;;
  help|-h|--help)
    sed -n '2,21p' "$0" | sed 's/^# \{0,1\}//'
    ;;
  *)
    echo "unknown command: $cmd (bash $0 help)" >&2
    exit 2
    ;;
esac
