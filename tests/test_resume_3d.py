"""Final-epoch validation and crash-safe resume of train_model_3d: CPU, synthetic volumes, tiny model."""
import numpy as np
import pytest
import torch
import torch.nn as nn

import octseg.train3d as train3d_mod
from octseg.config import Config
from octseg.resume import STATE_NAME, ResumeError

EPOCHS = 4
CRASH_AFTER = 2


class Interrupted(Exception):
    pass


class TinyVolumeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 2, 3, padding=1)

    def forward(self, x):
        return self.conv(x)


class FakeTransforms:
    def set_random_state(self, seed=None):
        return self

    def __call__(self, item):
        return {
            "image": torch.from_numpy(item["image"]).float() / 255.0,
            "label": torch.from_numpy(item["label"]),
        }


def fake_load_volume(record, size):
    rng = np.random.default_rng(int(record[1:]))
    return (
        rng.integers(0, 255, (4, 8, 8), dtype=np.uint8),
        rng.integers(0, 2, (4, 8, 8), dtype=np.uint8),
    )


def weight_based_validation(model, val_volumes, cfg):
    """Deterministic stand-in for sliding-window validation: a positive score that depends on the weights."""
    score = torch.sigmoid(sum(p.detach().sum() for p in model.parameters())).item()
    return score, 1.0


@pytest.fixture
def cfg():
    return Config(
        ARCH="swin_unetr_3d", MODEL_NAME="nvidia/mit-b0", NUM_LABELS=2, USE_AMP=False, USE_DYNAMIC_WEIGHTS=False,
        CLASS_WEIGHTS=[1.0, 1.0], BATCH_SIZE=2, ACCUMULATION_STEPS=1, WARMUP_EPOCHS=1, EPOCHS=EPOCHS,
        DEVICE_OVERRIDE="cpu", MIN_REGION_SIZE=0, LR=1e-2, VAL_INTERVAL=1,
    )


@pytest.fixture(autouse=True)
def synthetic_training(monkeypatch):
    monkeypatch.setattr(train3d_mod, "split_files", lambda cfg, split: ([f"v{i}" for i in range(4)], [f"m{i}" for i in range(4)]))
    monkeypatch.setattr(train3d_mod, "group_volumes", lambda imgs, masks: list(imgs))
    monkeypatch.setattr(train3d_mod, "load_volume", fake_load_volume)
    monkeypatch.setattr(train3d_mod, "train_transforms_3d", lambda cfg: FakeTransforms())
    monkeypatch.setattr(train3d_mod, "build_swin_unetr", lambda cfg, pretrained=True: TinyVolumeNet())
    monkeypatch.setattr(train3d_mod, "validate_3d", weight_based_validation)


@pytest.fixture
def crash_after(monkeypatch):
    """Returns arm(n): the validation pass of epoch n + 1 raises, i.e. a restart after n saved epochs.

    ``arm.disarm()`` restores the stand-in validation; ``arm.calls`` counts validation passes since arming.
    """
    def arm(n):
        arm.calls = 0

        def validate(model, val_volumes, cfg):
            arm.calls += 1
            if arm.calls > n:
                raise Interrupted
            return weight_based_validation(model, val_volumes, cfg)

        monkeypatch.setattr(train3d_mod, "validate_3d", validate)

    def disarm():
        arm.calls = 0

        def validate(model, val_volumes, cfg):
            arm.calls += 1
            return weight_based_validation(model, val_volumes, cfg)

        monkeypatch.setattr(train3d_mod, "validate_3d", validate)

    arm.disarm = disarm
    arm.calls = 0
    return arm


def read_state(run_dir):
    return torch.load(run_dir / STATE_NAME, map_location="cpu", weights_only=True)


def test_single_epoch_run_validates_and_writes_best_model(tmp_path, cfg):
    cfg.VAL_INTERVAL = 10
    train3d_mod.train_model_3d(str(tmp_path), cfg, epochs=1)

    assert (tmp_path / "best_model.pth").is_file()
    state = read_state(tmp_path)
    assert state["epoch"] == 1
    assert len(state["history"]["miou"]) == 1
    assert state["best_miou"] == state["history"]["miou"][0] > 0.0


def test_final_epoch_is_validated_off_interval(tmp_path, cfg):
    cfg.VAL_INTERVAL = 3
    train3d_mod.train_model_3d(str(tmp_path), cfg, epochs=4)

    assert len(read_state(tmp_path)["history"]["miou"]) == 2


def test_resume_continues_from_saved_epoch_and_matches_uninterrupted_run(tmp_path, cfg, crash_after):
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    train3d_mod.train_model_3d(str(full_dir), cfg)

    run_dir = tmp_path / "crashed"
    run_dir.mkdir()
    crash_after(CRASH_AFTER)
    with pytest.raises(Interrupted):
        train3d_mod.train_model_3d(str(run_dir), cfg)
    interrupted = read_state(run_dir)
    assert interrupted["epoch"] == CRASH_AFTER
    assert len(interrupted["history"]["miou"]) == CRASH_AFTER
    assert not (run_dir / "last_state.tmp.pth").exists()

    crash_after.disarm()
    train3d_mod.train_model_3d(str(run_dir), cfg, resume=True)

    assert crash_after.calls == EPOCHS - CRASH_AFTER
    resumed, reference = read_state(run_dir), read_state(full_dir)
    assert resumed["epoch"] == reference["epoch"] == EPOCHS
    assert resumed["scheduler"]["last_epoch"] == reference["scheduler"]["last_epoch"] == EPOCHS
    assert resumed["history"]["miou"][:CRASH_AFTER] == interrupted["history"]["miou"]
    assert resumed["history"] == reference["history"]
    assert resumed["best_miou"] == reference["best_miou"]
    for key, value in reference["model"].items():
        assert torch.allclose(resumed["model"][key], value, atol=1e-6), key


def test_resume_without_state_refuses_to_start_from_scratch(tmp_path, cfg):
    with pytest.raises(ResumeError, match="not found"):
        train3d_mod.train_model_3d(str(tmp_path), cfg, resume=True)
    assert not (tmp_path / "best_model.pth").exists()
