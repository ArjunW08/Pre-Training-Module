"""scripts/prepare_data.py end to end: Hub input, pushing, reruns and the unusable-record limit."""

import json
import runpy
import sys

import pytest
import zstandard

from ptm import hub
from tests.fake_hub import FakeHub


@pytest.fixture
def fake(tmp_path, monkeypatch):
    api = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(hub, "client", lambda: api)
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    return api


def prepare(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["prepare_data.py", *map(str, args)])
    runpy.run_path("scripts/prepare_data.py", run_name="__main__")


def text_repo(fake, docs, bad=0):
    repo = fake.root / "dataset" / "me" / "text"
    repo.mkdir(parents=True)
    lines = [json.dumps({"text": d}) for d in docs] + ["{broken"] * bad
    (repo / "a.jsonl.zst").write_bytes(zstandard.ZstdCompressor().compress("\n".join(lines).encode()))


def test_from_hub_text_to_hub_tokens_and_rerun(fake, tmp_path, monkeypatch, capsys):
    text_repo(fake, [f"Document {i}. " * 30 for i in range(40)])
    args = [tmp_path / "out", "--files", "hf://datasets/me/text/a.jsonl.zst", "--push-to",
            "hf://datasets/me/tokens/a", "--val-tokens", "500", "--shard-tokens", "2000", "--processes", "1"]
    prepare(monkeypatch, *args)
    meta = json.loads((fake.root / "dataset" / "me" / "tokens" / "a" / "meta.json").read_text())
    assert meta["documents"] == 40 and meta["skipped"] == 0
    assert not (tmp_path / ".downloads" / "a.jsonl.zst").exists()  # downloads are removed

    prepare(monkeypatch, *args)
    assert "already on the Hub" in capsys.readouterr().out

    (fake.root / "dataset" / "me" / "tokens" / "a" / "meta.json").unlink()  # the push was lost
    prepare(monkeypatch, *args)
    out = capsys.readouterr().out
    assert "reusing it" in out and "pushed and checked" in out


def test_too_many_unusable_records_fail_before_pushing(fake, tmp_path, monkeypatch):
    text_repo(fake, [f"Document {i}. " * 30 for i in range(40)], bad=5)
    with pytest.raises(SystemExit, match="unusable"):
        prepare(monkeypatch, tmp_path / "out", "--files", "hf://datasets/me/text/a.jsonl.zst", "--push-to",
                "hf://datasets/me/tokens/a", "--val-tokens", "500", "--processes", "1")
    assert not hub.file_exists("hf://datasets/me/tokens/a", "meta.json")


def test_local_glob_without_matches(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no files match"):
        prepare(monkeypatch, tmp_path / "out", "--files", str(tmp_path / "*.jsonl"))
