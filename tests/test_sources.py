"""Reading raw documents from .jsonl, .parquet and .txt files, compressed or not."""

import gzip
import json

import pytest
import zstandard

from ptm.data.sources import SourceStats, is_supported, read_documents

LINES = [json.dumps({"text": "first doc"}), "{broken json", json.dumps({"other": "no text field"}),
         "", json.dumps({"text": ""}), json.dumps({"text": 42}), json.dumps({"text": "second doc"})]


def test_jsonl_plain_zst_and_gz(tmp_path):
    data = ("\n".join(LINES) + "\n").encode()
    (tmp_path / "a.jsonl").write_bytes(data)
    (tmp_path / "b.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress(data))
    (tmp_path / "c.jsonl.gz").write_bytes(gzip.compress(data))
    for name in ("a.jsonl", "b.jsonl.zst", "c.jsonl.gz"):
        stats = SourceStats()
        assert list(read_documents([tmp_path / name], stats=stats)) == ["first doc", "second doc"]
        assert (stats.documents, stats.skipped) == (2, 4)


def test_txt_and_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    (tmp_path / "one.txt").write_text("a whole file")
    pq.write_table(pa.table({"content": ["x", None, "y"]}), tmp_path / "d.parquet")
    stats = SourceStats()
    docs = list(read_documents([tmp_path / "one.txt"], stats=stats))
    docs += list(read_documents([tmp_path / "d.parquet"], field="content", stats=stats))
    assert docs == ["a whole file", "x", "y"] and stats.skipped == 1
    with pytest.raises(KeyError, match="no column"):
        list(read_documents([tmp_path / "d.parquet"], field="text"))


def test_unsupported(tmp_path):
    assert is_supported("x.jsonl.zst") and is_supported("x.parquet") and not is_supported("x.csv")
    with pytest.raises(ValueError, match="unsupported"):
        list(read_documents([tmp_path / "x.csv"]))
