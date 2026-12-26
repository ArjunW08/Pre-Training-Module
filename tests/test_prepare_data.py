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


class PrepareInProcess:
    """Runs the prepare_data.py command of scripts/prepare_many.py in this process, so it sees the fake Hub."""

    def __init__(self, cmd, **kwargs):
        self.cmd = cmd

    def wait(self, timeout=None):
        old = sys.argv
        sys.argv = self.cmd[1:]
        try:
            runpy.run_path(self.cmd[1], run_name="__main__")
        except SystemExit as error:
            return error.code if isinstance(error.code, int) else 1
        except Exception:  # noqa: BLE001  (a real child process would exit with code 1)
            return 1
        finally:
            sys.argv = old
        return 0


def test_prepare_many(fake, tmp_path, monkeypatch, capsys):
    import subprocess

    text_repo(fake, [f"Document {i}. " * 30 for i in range(40)])
    monkeypatch.setattr(subprocess, "Popen", PrepareInProcess)
    monkeypatch.setattr(sys, "argv", ["prepare_many.py", "--tokens", "hf://datasets/me/tokens",
                                      "--text", "a=hf://datasets/me/text/a.jsonl.zst",
                                      "--text", "missing=hf://datasets/me/text/nothing.jsonl.zst",
                                      "--data-dir", str(tmp_path / "data"), "--val-tokens", "500",
                                      "--processes", "1"])
    with pytest.raises(SystemExit, match="some datasets failed"):
        runpy.run_path("scripts/prepare_many.py", run_name="__main__")
    out = capsys.readouterr().out
    assert "a              on the Hub" in out and "missing        FAILED" in out
    assert (fake.root / "dataset" / "me" / "tokens" / "a" / "meta.json").exists()
    assert (tmp_path / "data" / "a" / "meta.json").exists()  # kept for train_many --data-dir


def test_no_token_fails_before_tokenizing(fake, tmp_path, monkeypatch):
    text_repo(fake, ["Document. " * 30] * 5)
    fake.user = None
    with pytest.raises(SystemExit, match="no usable Hugging Face token"):
        prepare(monkeypatch, tmp_path / "out", "--files", "hf://datasets/me/text/a.jsonl.zst",
                "--push-to", "hf://datasets/me/tokens/a")
    assert not (tmp_path / "out").exists()
