"""Console backend. Also appends every record to OUT_DIR/log.jsonl for plots."""

import json
import time
from pathlib import Path


class ConsoleLogger:
    def __init__(self, out_dir: str | Path | None = None, enabled: bool = True):
        self.enabled = enabled
        self.file = Path(out_dir) / "log.jsonl" if out_dir and enabled else None
        self.history: list[dict] = []

    def log(self, step: int, **metrics) -> None:
        if not self.enabled:
            return
        record = {"step": step, **metrics}
        self.history.append(record)
        parts = [f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in metrics.items()]
        print(f"step {step:>6} | " + " | ".join(parts), flush=True)
        if self.file:
            with self.file.open("a") as f:
                f.write(json.dumps({"time": time.time(), **record}) + "\n")

    def text(self, message: str) -> None:
        if self.enabled:
            print(message, flush=True)
