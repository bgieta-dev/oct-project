"""Region cleaning in train-time validation: CPU, synthetic data."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from octseg.config import CONFIG_DIR, load_config
from octseg.train import validate


@pytest.mark.parametrize("name, keeps_thin_region", [
    ("base", False), ("irf_expert", False), ("base_2d", True), ("srf_expert", True), ("ped_expert", True),
])
def test_validation_opens_label_one_only_where_the_recipe_does(name, keeps_thin_region, monkeypatch):
    """A 2-px-thin, 120-px label-1 region passes the size filter but does not survive a 3x3 opening."""
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    monkeypatch.setattr(cfg, "DEVICE_OVERRIDE", "cpu")
    labels = torch.zeros(1, 64, 64, dtype=torch.long)
    labels[0, 30:32, 2:62] = 1

    class PerfectModel(torch.nn.Module):
        def forward(self, pixel_values):
            return SimpleNamespace(logits=F.one_hot(labels, cfg.NUM_LABELS).permute(0, 3, 1, 2).float())

    _, mhd95 = validate(PerfectModel(), [{"pixel_values": torch.zeros(1, 3, 64, 64), "labels": labels}], cfg)
    assert mhd95 == (0.0 if keeps_thin_region else 100.0)
