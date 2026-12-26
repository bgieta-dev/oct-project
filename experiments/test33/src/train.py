import logging
import os
import random

import albumentations as A
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from octseg.config import Config
from octseg.dataset import OCTDataset
from octseg.losses import BoundaryLoss, FocalLoss, TverskyLoss
from octseg.metrics import SegmentationMetrics
from octseg.model import build_2d_model, build_processor
from octseg.optim import build_optimizer
from octseg.postprocess import clean_regions
from octseg.resume import apply_state, load_state, save_state
from octseg.splits import split_files
from octseg.viz import plot_history

log = logging.getLogger(__name__)


def seed_everything(seed):
    """Seeds python, numpy and torch (CPU + CUDA). cudnn determinism is deliberately not forced."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def calculate_dynamic_weights(mask_paths, num_classes, target_class=None):
    log.info("Calculating dynamic class weights...")
    counts = np.zeros(num_classes)
    for p in tqdm(mask_paths, desc="Scanning masks"):
        m = np.array(Image.open(p))
        if target_class is not None:
            binary_m = np.zeros_like(m)
            binary_m[m == target_class] = 1
            m = binary_m
        counts += np.bincount(m.ravel(), minlength=num_classes)

    weights = 1.0 / (counts + 1.0)
    weights = weights / weights.sum() * num_classes

    if weights[0] > 0.2:
        weights[0] = 0.2
        remaining_sum = num_classes - 0.2
        other_weights_sum = weights[1:].sum()
        if other_weights_sum > 0:
            weights[1:] = (weights[1:] / other_weights_sum) * remaining_sum

    return weights


def validate(model, val_loader, cfg):
    """One validation pass. Returns (mIoU, mHD95); HD95 uses the 100-px penalty for missed/false classes.

    `cfg.VAL_IRF_OPEN` overrides `cfg.IRF_OPEN` here only, not in the test evaluation; None follows IRF_OPEN.
    """
    model.eval()
    metrics = SegmentationMetrics(cfg.NUM_LABELS, hd95_missing="penalty100", extended=False)
    with torch.no_grad():
        for batch in val_loader:
            pixel_values = batch["pixel_values"].to(cfg.DEVICE)
            labels_batch = batch["labels"].to(cfg.DEVICE)
            outputs = model(pixel_values=pixel_values)
            logits = F.interpolate(outputs.logits, size=labels_batch.shape[-2:], mode="bilinear", align_corners=False)
            preds = torch.argmax(logits, dim=1).cpu().numpy().astype(np.uint8)
            labels_np = labels_batch.cpu().numpy()

            min_sizes = cfg.CLASS_MIN_REGION_SIZES or cfg.MIN_REGION_SIZE
            irf_open = cfg.IRF_OPEN if cfg.VAL_IRF_OPEN is None else cfg.VAL_IRF_OPEN
            if cfg.MIN_REGION_SIZE > 0 or cfg.CLASS_MIN_REGION_SIZES:
                preds = np.array([clean_regions(p, min_sizes, irf_open=irf_open) for p in preds])

            for p, l_np in zip(preds, labels_np):
                metrics.update(l_np, p)
    result = metrics.compute()
    return result["mIoU"], result["mHD95"]


def train_model(output_dir, cfg: Config, epochs=None, save_path=None, resume=False):
    """Trains a 2D model (SegFormer or RETFound) and keeps the checkpoint with the best validation mIoU.

    After every epoch the full training state is written atomically to ``<output_dir>/last_state.pth``
    (see `octseg.resume`); ``best_model.pth`` stays a plain ``state_dict``.

    Args:
        output_dir: run directory (receives metrics.png, last_state.pth and, by default, best_model.pth).
        cfg: configuration object.
        epochs: overrides cfg.EPOCHS.
        save_path: checkpoint path (default: <output_dir>/best_model.pth).
        resume: continue the interrupted run in `output_dir` from its last completed epoch.

    Raises:
        octseg.resume.ResumeError: `resume` is set but last_state.pth is missing, unreadable, belongs to a
            different configuration, or the run already finished. Never falls back to training from scratch.
    """
    epochs = cfg.EPOCHS if epochs is None else epochs
    save_path = os.path.join(output_dir, "best_model.pth") if save_path is None else save_path
    resume_state = load_state(output_dir, cfg, epochs) if resume else None
    seed_everything(cfg.SEED)

    train_imgs, train_masks = split_files(cfg, "train")
    val_imgs, val_masks = split_files(cfg, "val")

    if cfg.USE_DYNAMIC_WEIGHTS:
        dyn_weights = calculate_dynamic_weights(train_masks, num_classes=cfg.NUM_LABELS, target_class=cfg.TARGET_CLASS)
        class_weights = torch.tensor(dyn_weights, dtype=torch.float32).to(cfg.DEVICE)
    else:
        class_weights = torch.tensor(cfg.CLASS_WEIGHTS).to(cfg.DEVICE)

    train_transform = A.Compose([
        A.CLAHE(clip_limit=2.0, p=0.5) if cfg.USE_CLAHE else A.NoOp(),
        A.RandomResizedCrop(size=cfg.AUG_SIZE, scale=cfg.AUG_SCALE, p=1.0),
        A.HorizontalFlip(p=cfg.AUG_PROBS["flip"]),
        A.Rotate(limit=10, p=cfg.AUG_PROBS["rotate"]),
        A.OneOf([A.ElasticTransform(alpha=1, sigma=50, p=1.0), A.GridDistortion(p=1.0)], p=0.4),
        A.RandomBrightnessContrast(p=cfg.AUG_PROBS["brightness"]),
        A.GaussNoise(p=cfg.AUG_PROBS["noise"]),
    ])

    val_transform = A.Compose([A.Resize(height=cfg.AUG_SIZE[0], width=cfg.AUG_SIZE[1])])

    processor = build_processor(cfg)

    train_ds = OCTDataset(train_imgs, train_masks, processor, transform=train_transform, cfg=cfg)
    val_ds = OCTDataset(val_imgs, val_masks, processor, transform=val_transform, cfg=cfg)

    generator = torch.Generator().manual_seed(cfg.SEED)
    train_loader = DataLoader(train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True,
                              generator=generator, worker_init_fn=_seed_worker)
    val_loader = DataLoader(val_ds, batch_size=cfg.BATCH_SIZE, num_workers=2, pin_memory=True)

    model = build_2d_model(cfg).to(cfg.DEVICE)

    optimizer, sam = build_optimizer(model, cfg)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=cfg.WARMUP_EPOCHS, num_training_steps=epochs
    )

    scaler = torch.amp.GradScaler(cfg.DEVICE.type, enabled=cfg.USE_AMP)
    focal_criterion = FocalLoss(alpha=class_weights, gamma=cfg.FOCAL_GAMMA)
    tversky_criterion = TverskyLoss(alpha=cfg.TVERSKY_ALPHA, beta=cfg.TVERSKY_BETA, num_classes=cfg.NUM_LABELS)
    boundary_criterion = BoundaryLoss(num_classes=cfg.NUM_LABELS)

    best_miou = 0.0
    history = {"loss": [], "miou": [], "mhd95": []}
    start_epoch = 0
    if resume_state is not None:
        start_epoch, best_miou, history = apply_state(resume_state, model, optimizer, scheduler, scaler, generator)
        del resume_state
        log.info(f"Resuming {output_dir} after epoch {start_epoch}/{epochs} (best mIoU so far: {best_miou:.4f})")

    for epoch in range(start_epoch, epochs):
        model.train()
        epoch_loss = 0
        optimizer.zero_grad()
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")
        for i, batch in enumerate(pbar):
            pixel_values = batch["pixel_values"].to(cfg.DEVICE)
            labels = batch["labels"].to(cfg.DEVICE)
            if sam is not None:
                optimizer.zero_grad()
                with torch.amp.autocast(cfg.DEVICE.type, enabled=cfg.USE_AMP):
                    outputs1 = model(pixel_values=pixel_values)
                    logits1 = F.interpolate(outputs1.logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                    main_loss1 = cfg.FOCAL_WEIGHT * focal_criterion(logits1, labels)
                    aux_loss1 = 0.0
                    if cfg.USE_TVERSKY:
                        aux_loss1 += cfg.TVERSKY_WEIGHT * tversky_criterion(logits1, labels)
                    if cfg.USE_BOUNDARY_LOSS:
                        b_alpha = cfg.BOUNDARY_ALPHA
                        b_w = min(b_alpha, (b_alpha / 10.0) + (epoch * (b_alpha / 40.0)))
                        aux_loss1 += b_w * boundary_criterion(F.softmax(logits1, dim=1), labels)
                    loss1 = main_loss1 + aux_loss1
                scaler.scale(loss1).backward()
                sam.first_step(zero_grad=True)

                with torch.amp.autocast(cfg.DEVICE.type, enabled=cfg.USE_AMP):
                    outputs2 = model(pixel_values=pixel_values)
                    logits2 = F.interpolate(outputs2.logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                    main_loss2 = cfg.FOCAL_WEIGHT * focal_criterion(logits2, labels)
                    aux_loss2 = 0.0
                    if cfg.USE_TVERSKY:
                        aux_loss2 += cfg.TVERSKY_WEIGHT * tversky_criterion(logits2, labels)
                    if cfg.USE_BOUNDARY_LOSS:
                        b_alpha = cfg.BOUNDARY_ALPHA
                        b_w = min(b_alpha, (b_alpha / 10.0) + (epoch * (b_alpha / 40.0)))
                        aux_loss2 += b_w * boundary_criterion(F.softmax(logits2, dim=1), labels)
                    loss2 = (main_loss2 + aux_loss2) / cfg.ACCUMULATION_STEPS
                scaler.scale(loss2).backward()
                sam.restore()

                if cfg.ACCUMULATION_STEPS > 1:
                    sam.accumulate_pass2()

                step_loss = loss2.item() * cfg.ACCUMULATION_STEPS
            else:
                with torch.amp.autocast(cfg.DEVICE.type, enabled=cfg.USE_AMP):
                    outputs = model(pixel_values=pixel_values)
                    logits = F.interpolate(outputs.logits, size=labels.shape[-2:], mode="bilinear", align_corners=False)
                    main_loss = cfg.FOCAL_WEIGHT * focal_criterion(logits, labels)
                    aux_loss = 0.0
                    if cfg.USE_TVERSKY:
                        aux_loss += cfg.TVERSKY_WEIGHT * tversky_criterion(logits, labels)
                    if cfg.USE_BOUNDARY_LOSS:
                        b_alpha = cfg.BOUNDARY_ALPHA
                        b_w = min(b_alpha, (b_alpha / 10.0) + (epoch * (b_alpha / 40.0)))
                        aux_loss += b_w * boundary_criterion(F.softmax(logits, dim=1), labels)
                    loss = (main_loss + aux_loss) / cfg.ACCUMULATION_STEPS
                scaler.scale(loss).backward()
                step_loss = loss.item() * cfg.ACCUMULATION_STEPS

            if (i + 1) % cfg.ACCUMULATION_STEPS == 0:
                if sam is not None and cfg.ACCUMULATION_STEPS > 1:
                    sam.flush_accumulated()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            epoch_loss += step_loss
            pbar.set_postfix({"loss": f"{step_loss:.4f}"})

        scheduler.step()

        if (epoch + 1) % cfg.VAL_INTERVAL == 0:
            curr_miou, curr_mhd95 = validate(model, val_loader, cfg)
            avg_loss = epoch_loss / len(train_loader)
            history["loss"].append(avg_loss)
            history["miou"].append(curr_miou)
            history["mhd95"].append(curr_mhd95)
            log.info(f"Epoch {epoch+1} | Loss: {avg_loss:.4f} | mIoU: {curr_miou:.4f} | mHD95: {curr_mhd95:.2f}")
            if curr_miou > best_miou:
                best_miou = curr_miou
                torch.save(model.state_dict(), save_path)
                log.info(f"New best model saved! (mIoU: {best_miou:.4f})")

        save_state(output_dir, cfg, epochs, epoch + 1, best_miou, history, model, optimizer, scheduler, scaler,
                   generator)
        plot_history(history, os.path.join(output_dir, "metrics.png"))
    if torch.cuda.is_available():
        log.info(f"Peak training VRAM: {torch.cuda.max_memory_allocated() / 2**20:.0f} MB")


def main():
    """Training only (no evaluation); `python -m octseg.pipeline` runs the full train/eval/attention pipeline."""
    import argparse
    from octseg.runs import add_resume_argument, start_run
    parser = argparse.ArgumentParser(description="Train a segmentation model (training only)")
    parser.add_argument("--config", default=None, help="YAML config (default: configs/base.yaml)")
    parser.add_argument("--output", default=None, help="Run directory (default: outputs/runs/<timestamp>_<name>)")
    parser.add_argument("--name", default="train", help="Run name suffix")
    parser.add_argument("--epochs", type=int, default=None, help="Override the number of epochs")
    add_resume_argument(parser)
    args = parser.parse_args()
    run_dir, cfg = start_run(args, parser)
    if cfg.ARCH == "swin_unetr_3d":
        from octseg.train3d import train_model_3d
        train_model_3d(str(run_dir), cfg, epochs=args.epochs, resume=bool(args.resume))
    else:
        train_model(str(run_dir), cfg, epochs=args.epochs, resume=bool(args.resume))


if __name__ == "__main__":
    main()
