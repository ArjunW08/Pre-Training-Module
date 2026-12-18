"""Resumed run reproduces the same losses."""

import pytest

from ptm.training.trainer import run
from tests.helpers import synthetic_data, tiny_config


def losses(history):
    return [r["loss"] for r in history if "loss" in r]


def test_resume_gives_the_same_losses(tmp_path):
    data = synthetic_data(tmp_path / "data")
    straight = losses(run(tiny_config(data, tmp_path / "straight", "train.max_steps=12")))

    first = losses(run(tiny_config(data, tmp_path / "split", "train.max_steps=12", "train.stop_at_step=5")))
    second = losses(run(tiny_config(data, tmp_path / "split", "train.max_steps=12")))
    assert len(first) == 5 and len(second) == 7
    assert first + second == pytest.approx(straight, rel=1e-6)


def test_finished_run_does_nothing_more(tmp_path):
    data = synthetic_data(tmp_path / "data")
    run(tiny_config(data, tmp_path / "run", "train.max_steps=3"))
    assert losses(run(tiny_config(data, tmp_path / "run", "train.max_steps=3"))) == []
