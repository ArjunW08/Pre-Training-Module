"""A stand-in for huggingface_hub.HfApi that keeps each repo in a local folder."""

import fnmatch
import shutil
from pathlib import Path
from types import SimpleNamespace


class HubError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status)


class FakeHub:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.commits: list[str] = []
        self.squashes = 0
        self.fail_uploads = 0  # the next n uploads raise a network error
        self.user = {"name": "me", "orgs": [{"name": "lab"}], "auth": {"accessToken": {"role": "write"}}}

    def _dir(self, repo_id: str, repo_type: str | None) -> Path:
        return self.root / (repo_type or "model") / repo_id

    def _existing(self, repo_id, repo_type) -> Path:
        path = self._dir(repo_id, repo_type)
        if not path.exists():
            raise HubError(404, f"repository {repo_id} not found")
        return path

    def whoami(self):
        if self.user is None:
            raise HubError(401, "invalid token")
        return self.user

    def repo_exists(self, repo_id, repo_type=None):
        return self._dir(repo_id, repo_type).exists()

    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=False):
        self._dir(repo_id, repo_type).mkdir(parents=True, exist_ok=exist_ok)

    def file_exists(self, repo_id, filename, repo_type=None):
        return (self._dir(repo_id, repo_type) / filename).is_file()

    def list_repo_files(self, repo_id, repo_type=None):
        root = self._existing(repo_id, repo_type)
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    def list_repo_tree(self, repo_id, path_in_repo=None, repo_type=None):
        root = self._existing(repo_id, repo_type)
        folder = root / path_in_repo if path_in_repo else root
        return [SimpleNamespace(path=p.relative_to(root).as_posix(), size=p.stat().st_size)
                for p in folder.iterdir() if p.is_file()]

    def hf_hub_download(self, repo_id, filename, repo_type=None, local_dir=None):
        src = self._existing(repo_id, repo_type) / filename
        if not src.is_file():
            raise HubError(404, f"{filename} not found in {repo_id}")
        dest = Path(local_dir or self.root / "cache" / repo_id) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return str(dest)

    def snapshot_download(self, repo_id, repo_type=None, allow_patterns=None, local_dir=None):
        for name in self.list_repo_files(repo_id, repo_type):
            if allow_patterns is None or any(fnmatch.fnmatch(name, p) for p in allow_patterns):
                self.hf_hub_download(repo_id, name, repo_type, local_dir)
        return str(local_dir)

    def upload_folder(self, repo_id, folder_path, repo_type=None, path_in_repo=None, commit_message="",
                      allow_patterns=None):
        if self.fail_uploads:
            self.fail_uploads -= 1
            raise ConnectionError("network is down")
        target = self._existing(repo_id, repo_type) / (path_in_repo or "")
        for src in Path(folder_path).rglob("*"):
            name = src.relative_to(folder_path).as_posix()
            if src.is_file() and (allow_patterns is None or any(fnmatch.fnmatch(name, p) for p in allow_patterns)):
                (target / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target / name)
        self.commits.append(commit_message)

    def super_squash_history(self, repo_id, repo_type=None, commit_message=None):
        self.squashes += 1
