"""hf:// URIs, retries, dataset push/fetch and run mirroring, against a fake Hub."""

import json

import pytest

from ptm import hub
from ptm.data.datasets.memmap_dataset import is_complete
from tests.fake_hub import FakeHub, HubError
from tests.helpers import synthetic_data


@pytest.fixture
def fake(tmp_path, monkeypatch):
    api = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(hub, "client", lambda: api)
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    return api


def test_parse():
    assert hub.parse("hf://datasets/me/text/a/b.zst") == hub.HubPath("me/text", "dataset", "a/b.zst")
    assert hub.parse("hf://me/run") == hub.HubPath("me/run", "model", "")
    assert str(hub.parse("hf://datasets/me/tok/justext/")) == "hf://datasets/me/tok/justext"
    for bad in ("me/run", "hf://datasets/me", "hf://"):
        with pytest.raises(ValueError):
            hub.parse(bad)


def test_retry_retries_transient_errors_only(monkeypatch):
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise HubError(503, "busy")
        return "ok"

    assert hub.retry(flaky, "flaky") == "ok" and len(calls) == 3
    calls.clear()

    def missing():
        calls.append(1)
        raise HubError(404, "no such repo")

    with pytest.raises(HubError):
        hub.retry(missing, "missing")
    assert len(calls) == 1


def test_download_files(fake, tmp_path):
    repo = fake.root / "dataset" / "me" / "text"
    (repo / "sub").mkdir(parents=True)
    for name in ("a.jsonl", "b.jsonl", "sub/c.jsonl", ".gitattributes"):
        (repo / name).write_text(name)
    get = lambda uri: [p.name for p in hub.download_files(uri, tmp_path / "dl")]
    assert get("hf://datasets/me/text/b.jsonl") == ["b.jsonl"]
    assert get("hf://datasets/me/text/*.jsonl") == ["a.jsonl", "b.jsonl", "c.jsonl"]
    assert get("hf://datasets/me/text/sub") == ["c.jsonl"]
    with pytest.raises(FileNotFoundError):
        get("hf://datasets/me/text/missing.jsonl")


def test_push_and_fetch_dataset(fake, tmp_path):
    local = synthetic_data(tmp_path / "local")
    hub.push_dataset(local, "hf://datasets/me/tokens/syn")
    assert hub.file_exists("hf://datasets/me/tokens/syn", "meta.json")

    val = hub.fetch_dataset("hf://datasets/me/tokens/syn", tmp_path / "val", split="val")
    assert is_complete(val, "val") and not is_complete(val)
    full = hub.fetch_dataset("hf://datasets/me/tokens/syn", tmp_path / "val")
    assert is_complete(full) and not (tmp_path / ".val.download").exists()
    fake.root.rename(tmp_path / "gone")  # a complete copy needs no network
    assert hub.fetch_dataset("hf://datasets/me/tokens/syn", tmp_path / "val") == full


def test_run_sync_push_pull_and_failures(fake, tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    (out / "latest.pt").write_bytes(b"step 5")
    (out / "log.jsonl").write_text('{"step": 0}\n')
    sync = hub.RunSync("hf://me/run", out)

    fake.fail_uploads = 2  # retried
    sync.push("step 5", wait=True)
    repo = fake.root / "model" / "me" / "run"
    assert (repo / "latest.pt").read_bytes() == b"step 5" and sync.error is None
    assert fake.squashes == 1 and not (out / ".hub_staging").exists()

    fake.fail_uploads = 100  # gives up without raising; training goes on
    sync.push("step 10", wait=True)
    assert isinstance(sync.error, ConnectionError)
    fake.fail_uploads = 0

    fresh = hub.RunSync("hf://me/run", tmp_path / "fresh")
    assert fresh.pull() and (tmp_path / "fresh" / "latest.pt").read_bytes() == b"step 5"
    assert not fresh.pull()  # a local checkpoint wins
    assert not hub.RunSync("hf://me/other", tmp_path / "other").pull()


def test_run_finished(fake):
    assert not hub.run_finished("hf://me/run")
    repo = fake.root / "model" / "me" / "run"
    repo.mkdir(parents=True)
    (repo / "summary.json").write_text(json.dumps({"finished": False}))
    assert not hub.run_finished("hf://me/run")
    (repo / "summary.json").write_text(json.dumps({"finished": True}))
    assert hub.run_finished("hf://me/run")


def test_check_write_access(fake):
    assert hub.check_write_access("hf://datasets/me/tokens", "hf://lab/run-a", "hf://Me/run") == "me"
    with pytest.raises(PermissionError, match="cannot write to repos of 'someone'"):
        hub.check_write_access("hf://me/run", "hf://someone/run")
    fake.user["auth"]["accessToken"]["role"] = "read"
    with pytest.raises(PermissionError, match="read-only"):
        hub.check_write_access("hf://me/run")
    fake.user = None
    with pytest.raises(PermissionError, match="no usable Hugging Face token"):
        hub.check_write_access("hf://me/run")
