#!/usr/bin/env bash
# Launch multi-GPU training with torchrun on one machine.
#   bash scripts/launch/torchrun.sh CONFIG [key=value ...]
# NGPU sets the number of GPUs (default: all visible).
set -euo pipefail
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
exec torchrun --standalone --nproc_per_node="$NGPU" "$(dirname "$0")/../train.py" "$@"
