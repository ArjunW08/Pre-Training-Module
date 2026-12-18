"""Entry point: train a model from a config file plus CLI overrides.

  python scripts/train.py configs/experiments/gpt2_tinystories.yaml train.max_steps=50
  bash scripts/launch/torchrun.sh configs/experiments/gpt2_124m_edu4_oxtract.yaml   # several GPUs

A run writes OUT_DIR/config.yaml, log.jsonl, latest.pt and summary.json, and
continues from latest.pt when it exists (train.resume=false starts over).
"""

import sys

from ptm.config import load_config
from ptm.training.trainer import run


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    run(load_config(sys.argv[1], sys.argv[2:]))


if __name__ == "__main__":
    main()
