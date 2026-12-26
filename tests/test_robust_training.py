"""Training survives lost machines, time limits and unknown GPUs."""

import pytest
import torch

from ptm import hub
from ptm.training.trainer import run
from tests.fake_hub import FakeHub
from tests.helpers import synthetic_data, tiny_config


def losses(history):
    return [r["loss"] for r in history if "loss" in r]


@pytest.fixture
def fake(tmp_path, monkeypatch):
    api = FakeHub(tmp_path / "hub")
    monkeypatch.setattr(hub, "client", lambda: api)
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    return api


def test_run_moves_to_a_fresh_machine_through_the_hub(fake, tmp_path):
    data = synthetic_data(tmp_path / "data")
    straight = losses(run(tiny_config(data, tmp_path / "straight", "train.max_steps=12")))
    hub.push_dataset(data, "hf://datasets/me/tokens/syn")
    remote = ["data.hub=hf://datasets/me/tokens/syn", "train.hub=hf://me/run", "train.ckpt_every=2"]

    # machine 1 downloads the data, trains 5 steps and is lost
    first = losses(run(tiny_config(tmp_path / "m1" / "data", tmp_path / "m1" / "run", "train.max_steps=12",
                                   "train.stop_at_step=5", *remote)))
    assert not hub.run_finished("hf://me/run")
    # machine 2 starts empty and resumes from the pushed checkpoint
    second = losses(run(tiny_config(tmp_path / "m2" / "data", tmp_path / "m2" / "run", "train.max_steps=12",
                                    *remote)))
    assert first + second == pytest.approx(straight, rel=1e-6)
    assert hub.run_finished("hf://me/run")
    log = (fake.root / "model" / "me" / "run" / "log.jsonl").read_text().splitlines()
    assert sum('"loss"' in line for line in log) == 12  # one log across both machines


def test_a_lost_final_push_is_repaired_by_a_rerun(fake, tmp_path):
    data = synthetic_data(tmp_path / "data")
    remote = ["train.hub=hf://me/run", "train.max_steps=4"]
    fake_repo = fake.root / "model" / "me" / "run"
    run(tiny_config(data, tmp_path / "m1", *remote))
    (fake_repo / "summary.json").unlink()  # the machine died before the summary arrived
    assert not hub.run_finished("hf://me/run")
    assert losses(run(tiny_config(data, tmp_path / "m2", *remote))) == []  # nothing to train again
    assert hub.run_finished("hf://me/run")

    fake.fail_uploads = 100  # a final push that keeps failing is an error, not a silent success
    (fake_repo / "summary.json").unlink()
    with pytest.raises(RuntimeError, match="final push"):
        run(tiny_config(data, tmp_path / "m2", *remote))


def test_max_hours_stops_and_saves(tmp_path):
    data = synthetic_data(tmp_path / "data")
    straight = losses(run(tiny_config(data, tmp_path / "straight", "train.max_steps=6")))
    first = losses(run(tiny_config(data, tmp_path / "run", "train.max_steps=6", "train.max_hours=1e-9")))
    assert len(first) == 1
    second = losses(run(tiny_config(data, tmp_path / "run", "train.max_steps=6")))
    assert first + second == pytest.approx(straight, rel=1e-6)


def test_auto_micro_batch_and_stored_schedule_length(tmp_path):
    import json

    data = synthetic_data(tmp_path / "data")
    out = tmp_path / "run"
    run(tiny_config(data, out, "data.micro_batch_size=0", "train.max_steps=-1", "train.stop_at_step=2"))
    summary = json.loads((out / "summary.json").read_text())
    assert summary["micro_batch_size"] == 8 and not summary["finished"]  # 256 tokens / 32 per row, <= 16

    state = torch.load(out / "latest.pt", weights_only=False)
    state["max_steps"] = 4  # resume follows the stored length, not one recomputed on this machine
    torch.save(state, out / "latest.pt")
    run(tiny_config(data, out, "data.micro_batch_size=4", "train.max_steps=-1"))
    summary = json.loads((out / "summary.json").read_text())
    assert summary["finished"] and summary["steps"] == 4


def test_non_finite_loss_stops_the_run(tmp_path):
    data = synthetic_data(tmp_path / "data")
    with pytest.raises(FloatingPointError, match="loss is"):
        run(tiny_config(data, tmp_path / "run", "train.max_steps=30", "optim.lr=1e30", "train.grad_clip=1e30"))


def test_a_newer_hub_checkpoint_beats_an_older_local_one(fake, tmp_path):
    """A persistent disk (a Lightning Studio) keeps an old checkpoint while the run went on elsewhere."""
    import json

    data = synthetic_data(tmp_path / "data")
    straight = losses(run(tiny_config(data, tmp_path / "straight", "train.max_steps=9")))
    remote = ["train.hub=hf://me/run", "train.max_steps=9", "train.ckpt_every=2"]
    studio, colab = tmp_path / "studio", tmp_path / "colab"
    first = losses(run(tiny_config(data, studio, *remote, "train.stop_at_step=3")))
    assert json.loads((studio / "latest.json").read_text()) == {"step": 3}
    second = losses(run(tiny_config(data, colab, *remote, "train.stop_at_step=6")))  # elsewhere, from the Hub
    third = losses(run(tiny_config(data, studio, *remote)))  # back on the studio: must start at step 6
    assert first + second + third == pytest.approx(straight, rel=1e-6)
    assert hub.run_finished("hf://me/run")


def test_sigint_stops_after_the_step_then_saves_and_pushes(fake, tmp_path, monkeypatch):
    import json
    import os
    import signal

    from ptm.training.trainer import Trainer

    data = synthetic_data(tmp_path / "data")
    straight = losses(run(tiny_config(data, tmp_path / "straight", "train.max_steps=8")))
    remote = ["train.hub=hf://me/run", "train.max_steps=8", "train.ckpt_every=100"]
    step_once = Trainer.train_step

    def interrupted(self, step):
        if step == 2:
            os.kill(os.getpid(), signal.SIGINT)  # Ctrl-C, or `run.sh stop`, during step 2
        return step_once(self, step)

    monkeypatch.setattr(Trainer, "train_step", interrupted)
    before = signal.getsignal(signal.SIGINT)
    first = losses(run(tiny_config(data, tmp_path / "m1", *remote)))
    assert len(first) == 3  # step 2 finished, then it stopped
    pushed = fake.root / "model" / "me" / "run"
    assert json.loads((pushed / "latest.json").read_text()) == {"step": 3}
    assert not json.loads((pushed / "summary.json").read_text())["finished"]
    assert signal.getsignal(signal.SIGINT) is before  # handlers restored

    monkeypatch.setattr(Trainer, "train_step", step_once)
    second = losses(run(tiny_config(data, tmp_path / "m2", *remote)))  # another machine, from the Hub
    assert first + second == pytest.approx(straight, rel=1e-6)
