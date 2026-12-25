import pytest
import torch
import torch.nn.functional as F

from octseg.config import CONFIG_DIR, load_config
from octseg.losses import FocalLoss, TverskyLoss


def test_tversky_zero_at_perfect_prediction():
    target = torch.randint(0, 4, (2, 16, 16))
    logits = F.one_hot(target, 4).permute(0, 3, 1, 2).float() * 50
    assert TverskyLoss(0.1, 0.9, 4)(logits, target).item() < 1e-4


def test_tversky_penalises_wrong_prediction():
    target = torch.randint(1, 4, (2, 16, 16))
    wrong = F.one_hot((target % 3) + 1, 4).permute(0, 3, 1, 2).float() * 50
    assert TverskyLoss(0.1, 0.9, 4)(wrong, target).item() > 0.9


def test_focal_reduces_to_cross_entropy_when_gamma_zero():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 4, 8, 8, generator=g)
    y = torch.randint(0, 4, (2, 8, 8), generator=g)
    assert torch.allclose(FocalLoss(gamma=0)(x, y), F.cross_entropy(x, y), atol=1e-6)


@pytest.mark.parametrize("name", ["srf_expert", "ped_expert"])
def test_fluid_expert_losses_are_cross_entropy_and_dice(name):
    """Values and gradients match, including for saturated logits where focal's (1 - pt) is exactly 0."""
    cfg = load_config(CONFIG_DIR / f"{name}.yaml")
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 2, (2, 8, 8), generator=g)
    logits = torch.randn(2, 2, 8, 8, generator=g)
    logits[0] = F.one_hot(y[0], 2).permute(2, 0, 1).float() * 200
    x = logits.requires_grad_()

    focal = FocalLoss(alpha=torch.tensor(cfg.CLASS_WEIGHTS), gamma=cfg.FOCAL_GAMMA)(x, y)
    tversky = TverskyLoss(cfg.TVERSKY_ALPHA, cfg.TVERSKY_BETA, cfg.NUM_LABELS)(x, y)
    p = torch.softmax(x, dim=1)[:, 1]
    dice = 1 - 2 * (p * y).sum() / (p.sum() + y.sum())

    for ours, reference in ((focal, F.cross_entropy(x, y)), (tversky, dice)):
        assert torch.allclose(ours, reference, atol=1e-6)
        ours_grad, = torch.autograd.grad(ours, x, retain_graph=True)
        reference_grad, = torch.autograd.grad(reference, x, retain_graph=True)
        assert torch.allclose(ours_grad, reference_grad, atol=1e-6)


def test_tversky_nd_matches_4d():
    loss_fn = TverskyLoss(0.1, 0.9, 4)
    g = torch.Generator().manual_seed(42)
    pred_4d = torch.randn(2, 4, 16, 16, generator=g)
    target_4d = torch.randint(0, 4, (2, 16, 16), generator=g)
    pred_5d = pred_4d.unsqueeze(2)  # [B, C, 1, H, W]
    target_5d = target_4d.unsqueeze(1)  # [B, 1, H, W]
    loss_4d = loss_fn(pred_4d, target_4d)
    loss_5d = loss_fn(pred_5d, target_5d)
    assert torch.allclose(loss_4d, loss_5d)
