"""Hugging Face Hub I/O: raw text and token shards in dataset repos, runs in model repos.

Locations are hf:// URIs, written as huggingface_hub's HfFileSystem writes them:

    hf://datasets/OWNER/NAME[/PATH]   a dataset repo, or a file, folder or glob inside it
    hf://OWNER/NAME[/PATH]            a model repo

Repos this module creates are private. The token comes from the HF_TOKEN
environment variable or `hf auth login`. Every network call is retried with
backoff, except errors that cannot succeed later (a missing repo or file, no
permission).
"""

import fnmatch
import json
import os
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from ptm.data.datasets.memmap_dataset import is_complete, verify_dataset

T = TypeVar("T")
RUN_FILES = ("latest.pt", "latest.json", "log.jsonl", "config.yaml", "summary.json")
PULL_FILES = ("latest.pt", "latest.json", "log.jsonl", "summary.json")


@dataclass(frozen=True)
class HubPath:
    repo_id: str
    repo_type: str  # "dataset" or "model"
    path: str = ""  # inside the repo; "" is the root

    def file(self, name: str) -> str:
        """Path in the repo of a file in this folder."""
        return f"{self.path}/{name}" if self.path else name

    def __str__(self) -> str:
        prefix = "hf://datasets/" if self.repo_type == "dataset" else "hf://"
        return prefix + "/".join(p for p in (self.repo_id, self.path) if p)


def is_hub(location: str | Path) -> bool:
    return str(location).startswith("hf://")


def parse(uri: str) -> HubPath:
    if not is_hub(uri):
        raise ValueError(f"{uri!r} is not an hf:// URI")
    rest, repo_type = uri[len("hf://"):].strip("/"), "model"
    if rest.startswith("datasets/"):
        rest, repo_type = rest[len("datasets/"):], "dataset"
    parts = rest.split("/")
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"{uri!r} is not hf://[datasets/]OWNER/NAME[/PATH]")
    return HubPath(f"{parts[0]}/{parts[1]}", repo_type, "/".join(p for p in parts[2:] if p))


def client():
    from huggingface_hub import HfApi

    return HfApi()


def check_write_access(*uris: str, api=None) -> str:
    """Fail early, before hours of work, when the token cannot create repos under the owners of uris.

    Returns the token's user name. Checks that a token is set, that it is not read-only, and
    that each owner is the user or one of their organizations.
    """
    api = api or client()
    try:
        info = retry(lambda: api.whoami(), "checking the Hugging Face token")
    except Exception as error:
        raise PermissionError("no usable Hugging Face token: set HF_TOKEN to a token with write access "
                              f"or run `hf auth login` ({type(error).__name__}: {error})") from error
    name = info.get("name", "?")
    role = info.get("auth", {}).get("accessToken", {}).get("role")
    if role == "read":
        raise PermissionError(f"the Hugging Face token of {name} is read-only; create one with write access")
    owners = {name.lower(), *(org.get("name", "").lower() for org in info.get("orgs", []))}
    for uri in uris:
        owner = parse(uri).repo_id.split("/")[0]
        if owner.lower() not in owners:
            raise PermissionError(f"{uri}: the Hugging Face token belongs to {name}, who cannot write to "
                                  f"repos of {owner!r}; fix the owner in the URI or use another token")
    return name


def _permanent(error: Exception) -> bool:
    """Whether retrying cannot help: a client error other than rate limiting, or a local problem."""
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None)
    if status is not None:
        return 400 <= status < 500 and status != 429
    return isinstance(error, (FileNotFoundError, PermissionError, ValueError, KeyError, TypeError))


def retry(fn: Callable[[], T], what: str, attempts: int = 6, wait: float = 10.0) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as error:  # network errors come in many types
            if attempt == attempts or _permanent(error):
                raise
            print(f"{what} failed ({type(error).__name__}: {error}); "
                  f"retry {attempt}/{attempts - 1} in {wait:.0f}s", flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 300)
    raise AssertionError("unreachable")


def file_exists(uri: str, name: str, api=None) -> bool:
    hp, api = parse(uri), api or client()
    if not retry(lambda: api.repo_exists(hp.repo_id, repo_type=hp.repo_type), f"checking {hp}"):
        return False
    return retry(lambda: api.file_exists(hp.repo_id, hp.file(name), repo_type=hp.repo_type),
                 f"checking {hp.file(name)}")


def read_json(uri: str, name: str, api=None) -> dict | None:
    """A JSON file of a repo folder, or None when it does not exist."""
    hp, api = parse(uri), api or client()
    if not file_exists(uri, name, api):
        return None
    path = retry(lambda: api.hf_hub_download(hp.repo_id, hp.file(name), repo_type=hp.repo_type),
                 f"downloading {hp.file(name)}")
    return json.loads(Path(path).read_text())


# Raw text ---------------------------------------------------------------------------------

def download_files(uri: str, dest: str | Path, api=None) -> list[Path]:
    """Download what uri names (one file, a folder, or a glob such as *.jsonl.zst) into dest.

    Returns the local paths in sorted order. Downloads resume after an interruption, and a
    file already in dest is not downloaded again.
    """
    hp, api = parse(uri), api or client()
    files = retry(lambda: api.list_repo_files(hp.repo_id, repo_type=hp.repo_type), f"listing {hp.repo_id}")
    files = [f for f in files if not any(part.startswith(".") for part in f.split("/"))]
    if any(c in hp.path for c in "*?["):
        chosen = fnmatch.filter(files, hp.path)
    elif hp.path in files:
        chosen = [hp.path]
    else:
        prefix = f"{hp.path}/" if hp.path else ""
        chosen = [f for f in files if f.startswith(prefix)]
    if not chosen:
        raise FileNotFoundError(f"nothing in {hp.repo_type} repo {hp.repo_id} matches {hp.path!r}")
    return [Path(retry(lambda f=f: api.hf_hub_download(hp.repo_id, f, repo_type=hp.repo_type, local_dir=dest),
                       f"downloading {f}"))
            for f in sorted(chosen)]


# Token shards -----------------------------------------------------------------------------

def fetch_dataset(uri: str, dest: str | Path, split: str = "all", api=None) -> Path:
    """Make dest a verified copy of the token-shard folder at uri (split "val": only its validation shards).

    Does nothing when dest is already complete. Files are downloaded into a hidden staging
    folder next to dest (so an interrupted download resumes), checked against meta.json,
    and moved into dest with meta.json last.
    """
    dest = Path(dest)
    if is_complete(dest, split):
        return dest
    hp, api = parse(uri), api or client()
    staging = dest.with_name(f".{dest.name}.download")
    meta_path = retry(lambda: api.hf_hub_download(hp.repo_id, hp.file("meta.json"), repo_type=hp.repo_type,
                                                  local_dir=staging), f"downloading {hp.file('meta.json')}")
    meta = json.loads(Path(meta_path).read_text())
    shards = meta["shards"] if split == "all" else meta["shards"][:meta["val_shards"]]
    patterns = [hp.file(s["file"]) for s in shards]
    print(f"downloading {len(shards)} shards ({sum(s['tokens'] for s in shards) / 1e6:,.0f}M tokens) "
          f"from {uri}", flush=True)
    retry(lambda: api.snapshot_download(hp.repo_id, repo_type=hp.repo_type, allow_patterns=patterns,
                                        local_dir=staging), f"downloading {uri}")
    src = staging / hp.path if hp.path else staging
    verify_dataset(src, split)
    dest.mkdir(parents=True, exist_ok=True)
    for s in shards:
        os.replace(src / s["file"], dest / s["file"])
    os.replace(src / "meta.json", dest / "meta.json")
    shutil.rmtree(staging, ignore_errors=True)
    verify_dataset(dest, split)
    return dest


def push_dataset(folder: str | Path, uri: str, api=None) -> None:
    """Upload a token-shard folder to uri in one commit and check every file's size on the Hub.

    The commit holds meta.json and the shards together, so meta.json on the Hub means the
    upload is complete.
    """
    folder, hp, api = Path(folder), parse(uri), api or client()
    meta = verify_dataset(folder)
    retry(lambda: api.create_repo(hp.repo_id, repo_type=hp.repo_type, private=True, exist_ok=True),
          f"creating {hp.repo_id}")
    names = ["meta.json", *(s["file"] for s in meta["shards"])]
    tokens = sum(s["tokens"] for s in meta["shards"])
    retry(lambda: api.upload_folder(repo_id=hp.repo_id, repo_type=hp.repo_type, folder_path=folder,
                                    path_in_repo=hp.path or None, allow_patterns=names,
                                    commit_message=f"{hp.path or 'dataset'}: {tokens:,} tokens"),
          f"uploading {folder} to {uri}")
    remote = {e.path.rsplit("/", 1)[-1]: getattr(e, "size", None)
              for e in retry(lambda: api.list_repo_tree(hp.repo_id, path_in_repo=hp.path or None,
                                                        repo_type=hp.repo_type), f"listing {uri}")}
    wrong = [n for n in names if remote.get(n) != (folder / n).stat().st_size]
    if wrong:
        raise RuntimeError(f"after the upload these files in {uri} are missing or the wrong size: {wrong}")


# Runs -------------------------------------------------------------------------------------

def checkpoint_path(location: str | Path, api=None) -> Path:
    """A local checkpoint file: location itself, or latest.pt of the run repo hf://OWNER/NAME (downloaded)."""
    if not is_hub(location):
        return Path(location)
    hp, api = parse(str(location)), api or client()
    return Path(retry(lambda: api.hf_hub_download(hp.repo_id, hp.file("latest.pt"), repo_type=hp.repo_type),
                      f"downloading {hp.file('latest.pt')}"))


def run_finished(uri: str, api=None) -> bool:
    """Whether the run repo at uri holds the summary of a finished run."""
    summary = read_json(uri, "summary.json", api)
    return bool(summary and summary.get("finished"))


def _step(path: Path) -> int | None:
    try:
        return int(json.loads(path.read_text())["step"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


class RunSync:
    """Mirror a run folder to a model repo, so a run survives the machine it runs on.

    pull() fetches the checkpoint and log into an empty run folder (a fresh Colab VM), or
    over an older local copy, so the trainer resumes from the latest step. push() uploads
    the run files in a background thread, so training does not wait; it stages hard links
    first, because checkpoint.save replaces latest.pt by rename and the staged link keeps the
    old file intact while it uploads. After each upload the repo history is squashed, so old
    checkpoints do not fill the storage quota.
    """

    def __init__(self, uri: str, out_dir: str | Path, api=None):
        self.hub, self.out, self.api = parse(uri), Path(out_dir), api or client()
        self.staging, self.thread, self.error = self.out / ".hub_staging", None, None

    def pull(self) -> bool:
        """Download the run files unless out_dir has a checkpoint at least as new; returns whether it did.

        A machine with a persistent disk (a Lightning Studio, a workstation) keeps its own
        latest.pt. That copy is used unless the Hub holds a later step, which happens when
        the run continued on another machine in between; resuming from the older local copy
        would then push it over the newer one.
        """
        hp, local = self.hub, self.out / "latest.pt"
        if not retry(lambda: self.api.repo_exists(hp.repo_id, repo_type=hp.repo_type), f"checking {hp}"):
            return False
        files = set(retry(lambda: self.api.list_repo_files(hp.repo_id, repo_type=hp.repo_type), f"listing {hp}"))
        if hp.file("latest.pt") not in files:
            return False
        if local.exists():
            remote_step = (read_json(str(hp), "latest.json", self.api) or {}).get("step")
            local_step = _step(self.out / "latest.json")
            if remote_step is None or local_step is None or remote_step <= local_step:
                return False
            print(f"{hp} is at step {remote_step}, ahead of the local checkpoint (step {local_step}); "
                  f"downloading it", flush=True)
        download = self.out / ".hub_download"
        self.out.mkdir(parents=True, exist_ok=True)
        for name in PULL_FILES:
            if hp.file(name) in files:
                path = retry(lambda n=name: self.api.hf_hub_download(hp.repo_id, hp.file(n), repo_type=hp.repo_type,
                                                                     local_dir=download), f"downloading {name}")
                os.replace(path, self.out / name)
            elif name != "latest.pt":
                (self.out / name).unlink(missing_ok=True)  # stale: from an older local session
        shutil.rmtree(download, ignore_errors=True)
        return True

    def push(self, message: str, folders: tuple[str, ...] = (), wait: bool = False) -> None:
        """Upload the run files (and the named subfolders of out_dir) in one commit."""
        self.wait()
        shutil.rmtree(self.staging, ignore_errors=True)
        self.staging.mkdir(parents=True)
        for name in RUN_FILES:
            src = self.out / name
            if src.exists():
                try:
                    os.link(src, self.staging / name)
                except OSError:
                    shutil.copy2(src, self.staging / name)
        for name in folders:
            if (self.out / name).is_dir():
                shutil.copytree(self.out / name, self.staging / name)
        self.thread = threading.Thread(target=self._upload, args=(message,), daemon=True)
        self.thread.start()
        if wait:
            self.wait()

    def _upload(self, message: str) -> None:
        hp = self.hub
        try:
            retry(lambda: self.api.create_repo(hp.repo_id, repo_type=hp.repo_type, private=True, exist_ok=True),
                  f"creating {hp.repo_id}")
            retry(lambda: self.api.upload_folder(repo_id=hp.repo_id, repo_type=hp.repo_type,
                                                 folder_path=self.staging, path_in_repo=hp.path or None,
                                                 commit_message=message), f"uploading to {hp}")
            self.error = None
            print(f"pushed to {hp}: {message}", flush=True)
        except Exception as error:  # noqa: BLE001  (a failed push must not stop training)
            self.error = error
            print(f"WARNING: pushing to {hp} failed ({type(error).__name__}: {error}). Training goes on; "
                  f"the next checkpoint tries again.", flush=True)
            return
        try:
            self.api.super_squash_history(hp.repo_id, repo_type=hp.repo_type, commit_message=message)
        except Exception as error:  # noqa: BLE001  (squashing only saves storage)
            print(f"note: could not squash the history of {hp} ({error})", flush=True)

    def wait(self) -> None:
        """Block until the running upload has finished."""
        if self.thread is not None:
            self.thread.join()
            self.thread = None
        shutil.rmtree(self.staging, ignore_errors=True)
