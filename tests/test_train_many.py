"""scripts/train_many.py: one run per dataset, skipping finished runs, and the budget plan."""

import runpy
import subprocess
import sys
from typing import ClassVar

import pytest

from ptm import hub
from ptm.config import load_config
from ptm.training.trainer import run
from tests.fake_hub import FakeHub
from tests.helpers import TINY, synthetic_data

EXPERIMENT = "configs/experiments/gpt2_tinystories.yaml"


class InProcess:
    """Runs the train.py command in this process, so it sees the fake Hub."""

    calls: ClassVar[list[list[str]]] = []

    def __init__(self, cmd, **kwargs):
        self.cmd = cmd

    def wait(self, timeout=None):
        InProcess.calls.append(self.cmd)
        run(load_config(self.cmd[2], self.cmd[3:]))
        return 0


@pytest.fixture
def fake(tmp_path, monkeypatch):
    api = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(hub, "client", lambda: api)
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    monkeypatch.setattr(subprocess, "Popen", InProcess)
    InProcess.calls = []
    for name, seed in (("a", 0), ("b", 1)):
        hub.push_dataset(synthetic_data(tmp_path / "local" / name, seed=seed), f"hf://datasets/me/tokens/{name}")
    return api


def train_many(monkeypatch, tmp_path, *args):
    monkeypatch.setattr(sys, "argv", ["train_many.py", EXPERIMENT, "--tokens", "hf://datasets/me/tokens",
                                      "--results", "hf://me/run-{name}", "--runs", "a", "b",
                                      "--data-dir", str(tmp_path / "data"), "--runs-dir", str(tmp_path / "runs"),
                                      *TINY, "train.max_steps=4", *args])
    runpy.run_path("scripts/train_many.py", run_name="__main__")


def test_trains_each_dataset_once(fake, tmp_path, monkeypatch, capsys):
    train_many(monkeypatch, tmp_path)
    assert len(InProcess.calls) == 2
    assert hub.run_finished("hf://me/run-a") and hub.run_finished("hf://me/run-b")
    assert not (tmp_path / "data" / "a").exists()  # shards deleted after the run

    train_many(monkeypatch, tmp_path)
    assert len(InProcess.calls) == 2  # nothing left to do
    assert capsys.readouterr().out.count("finished  hf://me/run-") == 4


def test_session_limit_stops_before_training(fake, tmp_path, monkeypatch, capsys):
    train_many(monkeypatch, tmp_path, "--session-hours", "0.01")
    assert InProcess.calls == [] and "used up" in capsys.readouterr().out


def test_plan(fake, tmp_path, monkeypatch, capsys):
    train_many(monkeypatch, tmp_path, "--plan", "--plan-steps", "10", "--units-per-hour", "12",
               "--budget-units", "100")
    out = capsys.readouterr().out
    assert "tokens/s" in out and "compute units" in out and "train.max_steps=" in out
    assert not hub.file_exists("hf://me/run-a", "latest.pt")  # the plan pushes nothing
    assert not (tmp_path / "runs" / ".benchmark").exists()


def test_rejects_bad_arguments(fake, tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        train_many(monkeypatch, tmp_path, "--sesion-hours", "3")  # a typo is not an override
