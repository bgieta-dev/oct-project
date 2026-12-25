"""Crash-safe resume of train_model: CPU, synthetic data, tiny model."""
import argparse
import logging
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import octseg.train as train_mod
from octseg.config import Config, save_config
from octseg.resume import STATE_NAME, ResumeError, load_state, save_state
from octseg.runs import add_resume_argument, start_run

EPOCHS = 4
CRASH_AFTER = 2


class Interrupted(Exception):
    pass


class TinySeg(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 2, 3, padding=1)

    def forward(self, pixel_values):
        return SimpleNamespace(logits=self.conv(pixel_values))


class FakeDataset(torch.utils.data.Dataset):
    def __init__(self, images, masks, processor, transform=None, cfg=None):
        gen = torch.Generator().manual_seed(len(images))
        self.x = torch.rand(len(images), 3, 16, 16, generator=gen)
        self.y = torch.randint(0, 2, (len(images), 16, 16), generator=gen)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"pixel_values": self.x[i], "labels": self.y[i]}


@pytest.fixture
def cfg():
    return Config(
        ARCH="segformer", MODEL_NAME="nvidia/mit-b0", NUM_LABELS=2, USE_AMP=False, USE_DYNAMIC_WEIGHTS=False,
        CLASS_WEIGHTS=[1.0, 1.0], BATCH_SIZE=2, ACCUMULATION_STEPS=1, WARMUP_EPOCHS=1, EPOCHS=EPOCHS,
        DEVICE_OVERRIDE="cpu", AUG_SIZE=(16, 16), USE_CLAHE=False, MIN_REGION_SIZE=0, LR=1e-2, VAL_INTERVAL=1,
    )


@pytest.fixture(autouse=True)
def synthetic_training(monkeypatch):
    monkeypatch.setattr(train_mod, "split_files", lambda cfg, split: ([f"img{i}" for i in range(8)], [f"m{i}" for i in range(8)]))
    monkeypatch.setattr(train_mod, "build_processor", lambda cfg: None)
    monkeypatch.setattr(train_mod, "OCTDataset", FakeDataset)
    monkeypatch.setattr(train_mod, "build_2d_model", lambda cfg: TinySeg())


@pytest.fixture
def crash_after(monkeypatch):
    """Returns arm(n): the validation pass of epoch n + 1 raises, i.e. a restart after n saved epochs.

    ``arm.disarm()`` restores the real validation.
    """
    real_validate = train_mod.validate

    def arm(n):
        calls = {"count": 0}

        def validate(model, loader, cfg):
            calls["count"] += 1
            if calls["count"] > n:
                raise Interrupted
            return real_validate(model, loader, cfg)

        monkeypatch.setattr(train_mod, "validate", validate)

    arm.disarm = lambda: monkeypatch.setattr(train_mod, "validate", real_validate)
    return arm


def read_state(run_dir):
    return torch.load(run_dir / STATE_NAME, map_location="cpu", weights_only=True)


def assert_same_weights(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert torch.allclose(a[key], b[key], atol=1e-6), key


def test_resume_matches_uninterrupted_run(tmp_path, cfg, crash_after):
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    train_mod.train_model(str(full_dir), cfg)

    run_dir = tmp_path / "crashed"
    run_dir.mkdir()
    crash_after(CRASH_AFTER)
    with pytest.raises(Interrupted):
        train_mod.train_model(str(run_dir), cfg)
    interrupted = read_state(run_dir)
    assert interrupted["epoch"] == CRASH_AFTER
    assert len(interrupted["history"]["miou"]) == CRASH_AFTER
    assert not (run_dir / "last_state.tmp.pth").exists()

    crash_after.disarm()
    train_mod.train_model(str(run_dir), cfg, resume=True)

    resumed, reference = read_state(run_dir), read_state(full_dir)
    assert len(resumed["history"]["miou"]) == EPOCHS
    assert resumed["epoch"] == reference["epoch"] == EPOCHS
    assert resumed["scheduler"]["last_epoch"] == reference["scheduler"]["last_epoch"] == EPOCHS
    assert resumed["optimizer"]["state"][0]["step"] == reference["optimizer"]["state"][0]["step"]
    assert resumed["optimizer"]["param_groups"][0]["lr"] == reference["optimizer"]["param_groups"][0]["lr"]
    assert resumed["history"] == reference["history"]
    assert resumed["best_miou"] == reference["best_miou"]
    assert_same_weights(resumed["model"], reference["model"])
    assert_same_weights(torch.load(run_dir / "best_model.pth", weights_only=True),
                        torch.load(full_dir / "best_model.pth", weights_only=True))


def test_resume_preserves_best_metric(tmp_path, cfg, crash_after):
    crash_after(CRASH_AFTER)
    with pytest.raises(Interrupted):
        train_mod.train_model(str(tmp_path), cfg)
    saved = read_state(tmp_path)
    assert saved["best_miou"] == max(saved["history"]["miou"]) > 0.0
    crash_after.disarm()
    train_mod.train_model(str(tmp_path), cfg, resume=True)
    resumed = read_state(tmp_path)
    assert resumed["best_miou"] == max(resumed["history"]["miou"]) >= saved["best_miou"]
    assert resumed["history"]["miou"][:CRASH_AFTER] == saved["history"]["miou"]
    best_weights = torch.load(tmp_path / "best_model.pth", weights_only=True)
    assert isinstance(best_weights, dict) and set(best_weights) == set(resumed["model"])


def test_resume_without_state_refuses_to_start_from_scratch(tmp_path, cfg):
    with pytest.raises(ResumeError, match="not found"):
        train_mod.train_model(str(tmp_path), cfg, resume=True)
    assert not (tmp_path / "best_model.pth").exists()
    assert not (tmp_path / STATE_NAME).exists()


def test_resume_finished_run_is_rejected(tmp_path, cfg):
    train_mod.train_model(str(tmp_path), cfg)
    before = read_state(tmp_path)
    with pytest.raises(ResumeError, match="already finished"):
        train_mod.train_model(str(tmp_path), cfg, resume=True)
    assert read_state(tmp_path)["epoch"] == before["epoch"] == EPOCHS


def test_resume_with_different_epochs_is_rejected(tmp_path, cfg, crash_after):
    crash_after(CRASH_AFTER)
    with pytest.raises(Interrupted):
        train_mod.train_model(str(tmp_path), cfg)
    with pytest.raises(ResumeError, match="epochs"):
        train_mod.train_model(str(tmp_path), cfg, epochs=EPOCHS + 1, resume=True)


def test_state_without_neighbor_offset_resumes_only_as_offset_one(tmp_path, cfg, crash_after):
    crash_after(CRASH_AFTER)
    with pytest.raises(Interrupted):
        train_mod.train_model(str(tmp_path), cfg)
    state = read_state(tmp_path)
    del state["fingerprint"]["NEIGHBOR_OFFSET"]
    torch.save(state, tmp_path / STATE_NAME)
    assert load_state(tmp_path, cfg, EPOCHS)["epoch"] == CRASH_AFTER
    with pytest.raises(ResumeError, match="NEIGHBOR_OFFSET"):
        load_state(tmp_path, replace(cfg, NEIGHBOR_OFFSET=0), EPOCHS)


def test_corrupt_state_is_rejected(tmp_path, cfg):
    (tmp_path / STATE_NAME).write_bytes(b"truncated")
    with pytest.raises(ResumeError, match="unreadable"):
        train_mod.train_model(str(tmp_path), cfg, resume=True)


def test_failed_save_keeps_previous_state(tmp_path, cfg, monkeypatch):
    model = TinySeg()
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    generator = torch.Generator().manual_seed(0)
    history = {"loss": [0.5], "miou": [0.4], "mhd95": [10.0]}
    save_state(tmp_path, cfg, EPOCHS, 1, 0.4, history, model, optimizer, scheduler, scaler, generator)
    original = (tmp_path / STATE_NAME).read_bytes()

    def failing_save(obj, f):
        f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", failing_save)
    with pytest.raises(OSError):
        save_state(tmp_path, cfg, EPOCHS, 2, 0.5, history, model, optimizer, scheduler, scaler, generator)

    assert (tmp_path / STATE_NAME).read_bytes() == original
    assert not (tmp_path / "last_state.tmp.pth").exists()


def make_args(**overrides):
    values = {"config": None, "output": None, "name": "run", "resume": None}
    values.update(overrides)
    return argparse.Namespace(**values)


def test_start_run_resume_reuses_directory_and_appends_log(tmp_path, cfg):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    save_config(cfg, run_dir / "config.yaml")
    (run_dir / "experiment.log").write_text("first session line\n")
    parser = argparse.ArgumentParser()
    add_resume_argument(parser)

    try:
        resolved_dir, resolved_cfg = start_run(make_args(resume=str(run_dir)), parser)
        logging.getLogger("octseg.test").info("second session line")
    finally:
        for handler in logging.root.handlers[:]:
            handler.close()
            logging.root.removeHandler(handler)

    assert resolved_dir == run_dir.resolve()
    assert resolved_cfg.MODEL_NAME == cfg.MODEL_NAME and resolved_cfg.EPOCHS == cfg.EPOCHS
    log_text = (run_dir / "experiment.log").read_text()
    assert log_text.startswith("first session line\n")
    assert "second session line" in log_text


@pytest.mark.parametrize("extra", [{"config": "x.yaml"}, {"output": "out"}])
def test_start_run_resume_rejects_conflicting_flags(tmp_path, extra):
    parser = argparse.ArgumentParser()
    add_resume_argument(parser)
    with pytest.raises(SystemExit):
        start_run(make_args(resume=str(tmp_path), **extra), parser)


def test_start_run_resume_requires_run_directory(tmp_path):
    parser = argparse.ArgumentParser()
    add_resume_argument(parser)
    with pytest.raises(SystemExit):
        start_run(make_args(resume=str(tmp_path / "missing")), parser)
