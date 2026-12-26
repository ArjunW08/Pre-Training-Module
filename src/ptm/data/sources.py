"""Read raw documents from local files.

Supported files, each optionally compressed as .zst or .gz:
  .jsonl / .ndjson  one JSON object per line; the document is the `field` value
  .parquet          the `field` column
  .txt              the whole file is one document

Records that cannot be used (a broken JSON line, a missing field, a value that is not
text, an empty document) are skipped and counted, not fatal, so one bad line cannot
stop a long run. The caller decides how many skips are acceptable.
"""

import gzip
import io
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

JSONL = (".jsonl", ".ndjson")
SUFFIXES = (*JSONL, ".parquet", ".txt")


@dataclass
class SourceStats:
    files: int = 0
    documents: int = 0
    skipped: int = 0

    def skipped_fraction(self) -> float:
        return self.skipped / max(self.documents + self.skipped, 1)


def base_name(path: Path) -> str:
    """The file name without a .zst or .gz suffix."""
    return path.name.removesuffix(".zst").removesuffix(".gz")


def is_supported(path: str | Path) -> bool:
    return base_name(Path(path)).endswith(SUFFIXES)


def open_binary(path: Path):
    """A binary stream of the decompressed file; the caller closes it."""
    if path.name.endswith(".zst"):
        import zstandard

        return zstandard.ZstdDecompressor().stream_reader(open(path, "rb"), closefd=True)
    if path.name.endswith(".gz"):
        return gzip.open(path, "rb")
    return open(path, "rb")


def read_documents(paths: Iterable[str | Path], field: str = "text",
                   stats: SourceStats | None = None) -> Iterator[str]:
    """Documents of the files, in the given order."""
    stats = stats if stats is not None else SourceStats()
    for path in map(Path, paths):
        name = base_name(path)
        stats.files += 1
        if name.endswith(JSONL):
            yield from _jsonl(path, field, stats)
        elif name.endswith(".parquet"):
            yield from _parquet(path, field, stats)
        elif name.endswith(".txt"):
            with open_binary(path) as f:
                yield from _keep(f.read().decode("utf-8", errors="replace"), stats)
        else:
            raise ValueError(f"unsupported file {path}; supported: {', '.join(SUFFIXES)} (optionally .zst/.gz)")


def _keep(text, stats: SourceStats) -> Iterator[str]:
    if isinstance(text, str) and text.strip():
        stats.documents += 1
        yield text
    else:
        stats.skipped += 1


def _jsonl(path: Path, field: str, stats: SourceStats) -> Iterator[str]:
    with open_binary(path) as f:
        for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
            if not line.strip():
                continue
            try:
                text = json.loads(line)[field]
            except (json.JSONDecodeError, KeyError, TypeError, IndexError):
                stats.skipped += 1
                continue
            yield from _keep(text, stats)


def _parquet(path: Path, field: str, stats: SourceStats) -> Iterator[str]:
    import pyarrow.parquet as pq

    file = pq.ParquetFile(path)
    if field not in file.schema_arrow.names:
        raise KeyError(f"{path} has no column {field!r}; columns: {file.schema_arrow.names}")
    for batch in file.iter_batches(columns=[field], batch_size=1024):
        for text in batch.column(0).to_pylist():
            yield from _keep(text, stats)
