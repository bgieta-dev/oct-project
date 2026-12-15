import os
import time
import logging
from datetime import timedelta

import cv2
import torch
import numpy as np
import albumentations as A
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import segmentation_models_pytorch as smp

from PIL import Image
from tqdm import tqdm
from torch.utils.data import DataLoader

from dataset import OCTDataset
import config
from utils import get_stratified_splits


def calculate_dynamic_weights(mask_paths, num_classes=config.NUM_LABELS):
    logging.info("Calculating dynamic class weights...")

    counts = np.zeros(num_classes)

    for path in tqdm(mask_paths, desc="Scanning masks"):
        mask = np.array(Image.open(path))
        counts += np.bincount(mask.flatten(), minlength=num_classes)

    weights = 1.0 / (counts + 1e-6)
    weights = weights / weights.sum() * num_classes
    weights[0] = min(weights[0], 0.2)

    return weights


class DiceBCELoss(torch.nn.Module):
    def __init__(self, class_weights):
        super().__init__()

        self.dice = smp.losses.DiceLoss(
            mode="multilabel",
            from_logits=True
        )

        pos_weight = class_weights.view(1, -1, 1, 1)

        self.bce = torch.nn.BCEWithLogitsLoss(
            pos_weight=pos_weight
        )

    def forward(self, logits, masks):
        masks_one_hot = torch.nn.functional.one_hot(
            masks,
            num_classes=config.NUM_LABELS
        ).permute(0, 3, 1, 2).float()

        loss_dice = self.dice(logits, masks_one_hot)
        loss_bce = self.bce(logits, masks_one_hot)

        return loss_dice + loss_bce

def build_model():
    model_name = getattr(config, "MODEL_NAME", "unet").lower()
    
    # Słownik mapujący nazwy na odpowiednie klasy modeli w smp
    arch_mapping = {
        "unet": smp.Unet,
        "attention_unet": smp.Unet,
        "unetplusplus": smp.UnetPlusPlus,  # <--- Obsługa UNet++
        "fpn": smp.FPN,
        "deeplabv3plus": smp.DeepLabV3Plus,
        "linknet": smp.Linknet,
        "manet": smp.MAnet,
    }
    
    model_class = arch_mapping.get(model_name, smp.Unet)
    
    kwargs = {
        "encoder_name": config.ENCODER_NAME,
        "encoder_weights": config.ENCODER_WEIGHTS, # Pamiętaj o None w eval.py / activation_visualizer.py
        "in_channels": config.IN_CHANNELS,
        "classes": config.NUM_CLASSES,
        "activation": None,
    }
    
    # Parametr uwagi dotyczy tylko zwykłego U-Neta / Attention U-Neta
    if model_name in ["unet", "attention_unet"]:
        kwargs["decoder_attention_type"] = getattr(config, "DECODER_ATTENTION_TYPE", None)

    model = model_class(**kwargs)
    return model.to(config.DEVICE) if hasattr(config, "DEVICE") else model


def clean_predictions(preds):
    if getattr(config, "MIN_REGION_SIZE", 0) <= 0:
        return preds

    cleaned_preds = []

    for pred in preds:
        new_pred = np.zeros_like(pred)

        for c in range(1, config.NUM_LABELS):
            c_mask = (pred == c).astype(np.uint8)

            num_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(
                c_mask,
                connectivity=8
            )

            for lbl in range(1, num_labels):
                if stats[lbl, cv2.CC_STAT_AREA] >= config.MIN_REGION_SIZE:
                    new_pred[labels_im == lbl] = c

        cleaned_preds.append(new_pred)

    return np.array(cleaned_preds)


def train_model(
    epochs=config.EPOCHS,
    save_path="best_model.pth",
    output_dir="."
):
    os.makedirs(output_dir, exist_ok=True)

    all_files = sorted(os.listdir(config.IMG_DIR))
    train_patients, val_patients, test_patients = get_stratified_splits(all_files)

    with open("test_patients.txt", "w") as f:
        f.write("\n".join(test_patients))

    with open("train_patients.txt", "w") as f:
        f.write("\n".join(train_patients))

    with open("val_patients.txt", "w") as f:
        f.write("\n".join(val_patients))
    
    logging.info(f"Zapisano podział: Train={len(train_patients)}, Val={len(val_patients)}, Test={len(test_patients)}")

    logging.info(
        f"Split: Train={len(train_patients)}, "
        f"Val={len(val_patients)}, Test={len(test_patients)}"
    )

    def get_paths(patient_list):
        imgs, masks = [], []

        for file in all_files:
            patient_id = "_".join(file.split("_")[:2])

            if patient_id in patient_list:
                imgs.append(os.path.join(config.IMG_DIR, file))
                masks.append(os.path.join(config.MASK_DIR, file))

        return imgs, masks

    train_imgs, train_masks = get_paths(train_patients)
    val_imgs, val_masks = get_paths(val_patients)

    if config.USE_DYNAMIC_WEIGHTS:
        dyn_weights = calculate_dynamic_weights(train_masks)
        logging.info(f"Dynamic weights: {dyn_weights}")
        class_weights = torch.tensor(
            dyn_weights,
            dtype=torch.float32,
            device=config.DEVICE
        )
    else:
        class_weights = torch.tensor(
            config.CLASS_WEIGHTS,
            dtype=torch.float32,
            device=config.DEVICE
        )

    aug_list = []

    if getattr(config, "USE_CLAHE", False):
        aug_list.append(
            A.CLAHE(
                clip_limit=2.0,
                tile_grid_size=(8, 8),
                p=0.5
            )
        )

    aug_list.extend([
        A.RandomResizedCrop(
            size=config.AUG_SIZE,
            scale=config.AUG_SCALE,
            p=1.0
        ),
        A.HorizontalFlip(p=config.AUG_PROBS["flip"]),
        A.Rotate(limit=10, p=config.AUG_PROBS["rotate"]),
        A.OneOf([
            A.ElasticTransform(
                alpha=1,
                sigma=50,
                alpha_affine=50,
                p=1.0
            ),
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.3,
                p=1.0
            )
        ], p=0.4),
        A.RandomBrightnessContrast(
            p=config.AUG_PROBS["brightness"]
        ),
        A.GaussNoise(
            std_range=(0.02, 0.1),
            p=config.AUG_PROBS["noise"]
        ),
    ])

    train_transform = A.Compose(aug_list)

    val_aug_list = []

    if getattr(config, "USE_CLAHE", False):
        val_aug_list.append(
            A.CLAHE(
                clip_limit=2.0,
                tile_grid_size=(8, 8),
                p=1.0
            )
        )

    val_aug_list.append(
        A.Resize(
            height=config.AUG_SIZE[0],
            width=config.AUG_SIZE[1]
        )
    )

    val_transform = A.Compose(val_aug_list)

    train_ds = OCTDataset(
        train_imgs,
        train_masks,
        transform=train_transform,
        use_25d=getattr(config, "USE_25D", False)
    )

    val_ds = OCTDataset(
        val_imgs,
        val_masks,
        transform=val_transform,
        use_25d=getattr(config, "USE_25D", False)
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    logging.info(
        f"Batch size: {config.BATCH_SIZE} | "
        f"Accumulation steps: {config.ACCUMULATION_STEPS} | "
        f"Effective batch size: "
        f"{config.BATCH_SIZE * config.ACCUMULATION_STEPS}"
    )

    model = build_model()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.LR,
        weight_decay=config.WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    criterion = smp.losses.TverskyLoss(
        mode='multiclass',
        alpha=0.7,  # waga dla False Negatives (pominięte piksele patologii)
        beta=0.3,   # waga dla False Positives
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=config.USE_AMP
    )

    best_miou = 0.0
    patience = getattr(config, "EARLY_STOPPING_PATIENCE", 20)
    epochs_no_improve = 0

    start_time = time.time()

    history = {
        "loss": [],
        "miou": []
    }

    logging.info(f"Starting training for {epochs} epochs...")
    logging.info(
        f"Model: {config.MODEL_NAME}, "
        f"Encoder: {config.ENCODER_NAME}, "
        f"Input channels: {config.IN_CHANNELS}, "
        f"Classes: {config.NUM_CLASSES}"
    )

    for epoch in range(epochs):
        epoch_start = time.time()
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{epochs}"
        )

        for i, batch in enumerate(pbar):
            images = batch["image"].to(config.DEVICE)
            masks = batch["mask"].to(config.DEVICE)

            with torch.amp.autocast(
                "cuda",
                enabled=config.USE_AMP
            ):
                logits = model(images)

                if logits.shape[-2:] != masks.shape[-2:]:
                    logits = torch.nn.functional.interpolate(
                        logits,
                        size=masks.shape[-2:],
                        mode="bilinear",
                        align_corners=False
                    )

                loss = criterion(logits, masks)
                loss = loss / config.ACCUMULATION_STEPS

            scaler.scale(loss).backward()

            if (i + 1) % config.ACCUMULATION_STEPS == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss += loss.item() * config.ACCUMULATION_STEPS

            pbar.set_postfix({
                "loss": f"{loss.item() * config.ACCUMULATION_STEPS:.4f}"
            })

        if len(train_loader) % config.ACCUMULATION_STEPS != 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()

        scheduler.step()

        avg_loss = epoch_loss / len(train_loader)

        if (epoch + 1) % config.VAL_INTERVAL == 0:
            model.eval()

            total_cm = np.zeros(
                (config.NUM_LABELS, config.NUM_LABELS),
                dtype=np.int64
            )

            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(config.DEVICE)
                    masks = batch["mask"].to(config.DEVICE)

                    with torch.amp.autocast(
                        "cuda",
                        enabled=config.USE_AMP
                    ):
                        logits = model(images)

                    if logits.shape[-2:] != masks.shape[-2:]:
                        logits = torch.nn.functional.interpolate(
                            logits,
                            size=masks.shape[-2:],
                            mode="bilinear",
                            align_corners=False
                        )

                    preds = logits.argmax(dim=1).cpu().numpy()
                    preds = clean_predictions(preds)

                    masks_np = masks.cpu().numpy()

                    valid = (
                        (masks_np >= 0)
                        & (masks_np < config.NUM_LABELS)
                    )

                    label_flat = masks_np[valid].astype(np.int64)
                    pred_flat = preds[valid].astype(np.int64)

                    total_cm += np.bincount(
                        config.NUM_LABELS * label_flat + pred_flat,
                        minlength=config.NUM_LABELS ** 2
                    ).reshape(config.NUM_LABELS, config.NUM_LABELS)

            tp = np.diag(total_cm)
            fp = total_cm.sum(axis=0) - tp
            fn = total_cm.sum(axis=1) - tp

            ious = tp / (tp + fp + fn + 1e-6)
            curr_miou = float(np.mean(ious))

            history["loss"].append(avg_loss)
            history["miou"].append(curr_miou)

            epoch_dur = time.time() - epoch_start

            logging.info(
                f"Epoch {epoch + 1} | "
                f"Loss: {avg_loss:.4f} | "
                f"mIoU: {curr_miou:.4f} | "
                f"Time: {int(epoch_dur)}s"
            )

            if curr_miou > best_miou:
                best_miou = curr_miou
                torch.save(model.state_dict(), save_path)

                logging.info(
                    f"New best model saved! "
                    f"mIoU: {best_miou:.4f}"
                )

                epochs_no_improve = 0
            else:
                epochs_no_improve += 1

                if epochs_no_improve >= patience:
                    logging.info(
                        f"Early stopping triggered after "
                        f"{epoch + 1} epochs!"
                    )
                    break

        else:
            history["loss"].append(avg_loss)

            logging.info(
                f"Epoch {epoch + 1} | "
                f"Loss: {avg_loss:.4f} | "
                f"Val skipped"
            )

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(history["loss"])
        plt.title("Loss History")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")

        plt.subplot(1, 2, 2)
        plt.plot(history["miou"])
        plt.title("mIoU History")
        plt.xlabel("Epoch")
        plt.ylabel("mIoU")

        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "metrics.png"))
        plt.close()

    logging.info(
        f"Training complete. Total time: "
        f"{str(timedelta(seconds=int(time.time() - start_time)))}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train_model()