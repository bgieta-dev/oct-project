import os
import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
import albumentations as A
from torch.utils.data import DataLoader
import warnings
from tqdm import tqdm
from medpy.metric.binary import hd95, asd
from scipy import ndimage
import cv2
import logging
import segmentation_models_pytorch as smp

from dataset import OCTDataset
import config
from utils import get_stratified_splits

warnings.filterwarnings("ignore", category=UserWarning)


class BoundaryPrecisionAnalyzer:
    """
    Analyzes boundary precision for fluid segmentation masks.
    """

    def extract_boundaries(self, mask):
        mask = (mask > 0).astype(np.uint8)
        kernel = np.ones((3, 3), np.uint8)

        dilated = cv2.dilate(mask, kernel, iterations=1)
        outer_boundary = dilated - mask

        eroded = cv2.erode(mask, kernel, iterations=1)
        inner_boundary = mask - eroded

        return outer_boundary, inner_boundary

    def calculate_metrics(self, image, mask):
        if image.max() > 1.0:
            image = image.astype(np.float32) / 255.0

        if len(image.shape) == 3:
            image = image[:, :, 0]

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8),
            connectivity=8
        )

        clean_mask = np.zeros_like(mask, dtype=np.uint8)

        for label in range(1, num_labels):
            if stats[label, cv2.CC_STAT_AREA] >= 10:
                clean_mask[labels == label] = 1

        if not np.any(clean_mask):
            return 0.0

        outer_b, inner_b = self.extract_boundaries(clean_mask)

        outer_intensities = image[outer_b == 1]
        inner_intensities = image[inner_b == 1]

        if len(outer_intensities) > 0 and len(inner_intensities) > 0:
            return float(np.mean(outer_intensities) - np.mean(inner_intensities))

        return 0.0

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


def get_class_iou(gt, pred, class_id):
    gt_c = gt == class_id
    pred_c = pred == class_id

    intersection = np.logical_and(gt_c, pred_c).sum()
    union = np.logical_or(gt_c, pred_c).sum()

    if union == 0:
        return 1.0

    return intersection / union


def activation_to_heatmap(activation, target_size):
    # activation shape: [C, H, W]
    act_map = activation.mean(dim=0).cpu().numpy()

    act_map = act_map - act_map.min()
    act_map = act_map / (act_map.max() + 1e-8)

    act_map = cv2.resize(
        act_map,
        (target_size[1], target_size[0])
    )

    return act_map


def plot_overall_cases(cases, titles, save_path, suptitle):
    plt.figure(figsize=(12, 18))

    for row, (case, title) in enumerate(zip(cases, titles)):
        iou, idx, img, gt, pred, _ = case

        plt.subplot(len(cases), 3, row * 3 + 1)
        plt.imshow(img, cmap="gray")
        plt.title(f"{title} OCT\nmIoU: {iou:.3f}, idx: {idx}")
        plt.axis("off")

        plt.subplot(len(cases), 3, row * 3 + 2)
        plt.imshow(
            gt,
            cmap="jet",
            vmin=0,
            vmax=config.NUM_LABELS - 1
        )
        plt.title("Ground Truth")
        plt.axis("off")

        plt.subplot(len(cases), 3, row * 3 + 3)
        plt.imshow(
            pred,
            cmap="jet",
            vmin=0,
            vmax=config.NUM_LABELS - 1
        )
        plt.title("Prediction")
        plt.axis("off")

    plt.suptitle(suptitle)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_additional_predictions(image_ious, output_dir):
    """
    Saves:
    - additional_predictions_overall.png
    - additional_predictions_per_class.png

    image_ious tuple:
    (
        fluid_miou,
        global_idx,
        orig_img,
        labels,
        pred,
        class_ious_dict
    )
    """

    if len(image_ious) >= 6:
        sorted_cases = sorted(image_ious, key=lambda x: x[0])

        overall_cases = [
            sorted_cases[0],
            sorted_cases[1],
            sorted_cases[len(sorted_cases) // 2],
            sorted_cases[len(sorted_cases) // 2 + 1],
            sorted_cases[-2],
            sorted_cases[-1],
        ]

        overall_titles = [
            "Overall Worst 1",
            "Overall Worst 2",
            "Overall Medium 1",
            "Overall Medium 2",
            "Overall Best 2",
            "Overall Best 1"
        ]

        overall_path = os.path.join(
            output_dir,
            "additional_predictions_overall.png"
        )

        plot_overall_cases(
            overall_cases,
            overall_titles,
            overall_path,
            "Additional Predictions - Overall"
        )

        logging.info(f"Saved additional predictions overview to {overall_path}")

    class_cases = []

    for class_id in [1, 2, 3]:
        class_name = config.CLASS_NAMES[class_id]

        cases_for_class = [
            case for case in image_ious
            if class_id in case[5]
        ]

        if len(cases_for_class) >= 3:
            cases_for_class = sorted(
                cases_for_class,
                key=lambda x: x[5][class_id]
            )

            selected = [
                cases_for_class[0],
                cases_for_class[len(cases_for_class) // 2],
                cases_for_class[-1],
            ]

            selected_titles = [
                f"{class_name} Worst",
                f"{class_name} Medium",
                f"{class_name} Best"
            ]

            for case, title in zip(selected, selected_titles):
                class_cases.append((case, title, class_id))

    if class_cases:
        plt.figure(figsize=(12, 18))

        for row, (case, title, class_id) in enumerate(class_cases):
            _, idx, img, gt, pred, class_ious_dict = case

            class_iou = class_ious_dict.get(class_id, 0.0)

            plt.subplot(len(class_cases), 3, row * 3 + 1)
            plt.imshow(img, cmap="gray")
            plt.title(f"{title} OCT\nIoU: {class_iou:.3f}, idx: {idx}")
            plt.axis("off")

            plt.subplot(len(class_cases), 3, row * 3 + 2)
            plt.imshow(
                gt,
                cmap="jet",
                vmin=0,
                vmax=config.NUM_LABELS - 1
            )
            plt.title("Ground Truth")
            plt.axis("off")

            plt.subplot(len(class_cases), 3, row * 3 + 3)
            plt.imshow(
                pred,
                cmap="jet",
                vmin=0,
                vmax=config.NUM_LABELS - 1
            )
            plt.title("Prediction")
            plt.axis("off")

        plt.suptitle("Additional Predictions - Per Class")
        plt.tight_layout()

        per_class_path = os.path.join(
            output_dir,
            "additional_predictions_per_class.png"
        )

        plt.savefig(per_class_path)
        plt.close()

        logging.info(f"Saved per-class additional predictions to {per_class_path}")


def evaluate_model(model_path="best_model.pth", output_dir="."):
    all_files = sorted(os.listdir(config.IMG_DIR))

    if os.path.exists("test_patients.txt"):
        with open("test_patients.txt", "r") as f:
            test_patients = f.read().splitlines()
        logging.info("Loaded test set from test_patients.txt")
    else:
        _, _, test_patients = get_stratified_splits(all_files)
        logging.info("Recreated stratified test split")

    test_imgs = [
        os.path.join(config.IMG_DIR, f)
        for f in all_files
        if "_".join(f.split("_")[:2]) in test_patients
    ]

    test_masks = [
        os.path.join(config.MASK_DIR, f)
        for f in all_files
        if "_".join(f.split("_")[:2]) in test_patients
    ]

    val_imgs, val_masks = test_imgs, test_masks

    model = build_model()

    try:
        model.load_state_dict(
            torch.load(
                model_path,
                map_location=config.DEVICE,
                weights_only=True
            ),
            strict=True
        )
        logging.info(f"Loaded weights from {model_path}")

    except RuntimeError as e:
        logging.warning(f"Strict load failed: {e}. Trying non-strict load...")

        model.load_state_dict(
            torch.load(
                model_path,
                map_location=config.DEVICE,
                weights_only=True
            ),
            strict=False
        )

        logging.warning(
            "Non-strict load complete. Results may be garbage if architectures mismatch!"
        )

    model.to(config.DEVICE).eval()

    val_transform = A.Compose([
        A.Resize(
            height=config.AUG_SIZE[0],
            width=config.AUG_SIZE[1]
        )
    ])

    ds = OCTDataset(
        val_imgs,
        val_masks,
        transform=val_transform,
        use_25d=getattr(config, "USE_25D", False)
    )

    loader = DataLoader(
        ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False
    )

    vis_indices = {}
    class_max_counts = {1: 0, 2: 0, 3: 0}

    logging.info("Scanning for best class-specific examples...")

    for idx, m_path in enumerate(val_masks):
        m = np.array(Image.open(m_path))

        for c in [1, 2, 3]:
            count = np.sum(m == c)

            if count > class_max_counts[c]:
                class_max_counts[c] = count
                vis_indices[c] = idx

    target_indices = list(vis_indices.values())

    logging.info(f"Fixed vis indices: {vis_indices}")

    total_cm = np.zeros(
        (config.NUM_LABELS, config.NUM_LABELS),
        dtype=np.int64
    )

    # Zmniejszono szerokość wykresu i kolumny z 4 na 3
    plt.figure(figsize=(15, 12))

    logging.info(f"Evaluating on {len(loader)} batches...")
    logging.info(
        f"Config: MODEL_NAME={config.MODEL_NAME}, "
        f"ENCODER={config.ENCODER_NAME}, "
        f"USE_25D={config.USE_25D}, "
        f"DEVICE={config.DEVICE}"
    )

    class_hd95_vals = {1: [], 2: [], 3: []}
    class_asd_vals = {1: [], 2: [], 3: []}

    class_region_counts_gt = {1: [], 2: [], 3: []}
    class_region_counts_pred = {1: [], 2: [], 3: []}

    class_boundary_diffs = {1: [], 2: [], 3: []}
    class_pixel_areas_gt = {1: [], 2: [], 3: []}

    boundary_analyzer = BoundaryPrecisionAnalyzer()
    image_ious = []

    global_idx = 0

    for batch in tqdm(loader):
        images = batch["image"].to(config.DEVICE)
        labels_batch = batch["mask"].numpy()
        orig_img_batch = images.detach().cpu().numpy()

        with torch.no_grad():
            logits = model(images)

            logits = torch.nn.functional.interpolate(
                logits,
                size=config.AUG_SIZE,
                mode="bilinear",
                align_corners=False
            )

            if config.USE_TTA:
                scales = getattr(config, "TTA_SCALES", [1.0])
                all_logits = [logits]

                for s in scales:
                    if s != 1.0:
                        scaled_size = (
                            int(config.AUG_SIZE[0] * s),
                            int(config.AUG_SIZE[1] * s)
                        )

                        scaled_images = torch.nn.functional.interpolate(
                            images,
                            size=scaled_size,
                            mode="bilinear",
                            align_corners=False
                        )
                    else:
                        scaled_images = images

                    s_logits = model(scaled_images)

                    s_logits = torch.nn.functional.interpolate(
                        s_logits,
                        size=config.AUG_SIZE,
                        mode="bilinear",
                        align_corners=False
                    )

                    all_logits.append(s_logits)

                    f_images = torch.flip(scaled_images, [3])
                    f_logits = model(f_images)

                    f_logits = torch.nn.functional.interpolate(
                        f_logits,
                        size=config.AUG_SIZE,
                        mode="bilinear",
                        align_corners=False
                    )

                    uf_logits = torch.flip(f_logits, [3])
                    all_logits.append(uf_logits)

                logits = torch.mean(torch.stack(all_logits), dim=0)

            preds_batch = logits.argmax(dim=1).cpu().numpy()

            if getattr(config, "MIN_REGION_SIZE", 0) > 0:
                cleaned_preds = []

                for p in preds_batch:
                    new_p = np.zeros_like(p)

                    for c in range(1, config.NUM_LABELS):
                        c_mask = (p == c).astype(np.uint8)

                        num_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(
                            c_mask,
                            connectivity=8
                        )

                        for label in range(1, num_labels):
                            if stats[label, cv2.CC_STAT_AREA] >= config.MIN_REGION_SIZE:
                                new_p[labels_im == label] = c

                    cleaned_preds.append(new_p)

                preds_batch = np.array(cleaned_preds)

        for b_idx in range(len(preds_batch)):
            labels = labels_batch[b_idx]
            pred = preds_batch[b_idx]

            orig_img = orig_img_batch[b_idx]

            if orig_img.shape[0] == 1:
                orig_img = orig_img[0]
            else:
                orig_img = np.transpose(orig_img, (1, 2, 0))

            # Jeśli obraz ma wiele kanałów (np. 3 lub 5 w trybie 2.5D), 
            # wybieramy środkowy kanał bezpośrednio do orig_img
            if orig_img.ndim == 3 and orig_img.shape[-1] > 1:
                center_ch = orig_img.shape[-1] // 2
                orig_img = orig_img[:, :, center_ch]

            i = global_idx
            global_idx += 1

            for c in [1, 2, 3]:
                gt_c = labels == c
                pred_c = pred == c

                if np.any(gt_c):
                    class_pixel_areas_gt[c].append(int(np.sum(gt_c)))

                    diff = boundary_analyzer.calculate_metrics(orig_img, gt_c)
                    class_boundary_diffs[c].append(diff)

                    _, gt_num = ndimage.label(gt_c)
                    class_region_counts_gt[c].append(gt_num)

                if np.any(pred_c):
                    _, pred_num = ndimage.label(pred_c)
                    class_region_counts_pred[c].append(pred_num)

                if np.any(gt_c) and np.any(pred_c):
                    try:
                        class_hd95_vals[c].append(hd95(pred_c, gt_c))
                        class_asd_vals[c].append(asd(pred_c, gt_c))
                    except Exception:
                        pass

            mask = (labels >= 0) & (labels < config.NUM_LABELS)

            label_flat = labels[mask].astype(np.int64)
            pred_flat = pred[mask].astype(np.int64)

            total_cm += np.bincount(
                config.NUM_LABELS * label_flat + pred_flat,
                minlength=config.NUM_LABELS ** 2
            ).reshape(config.NUM_LABELS, config.NUM_LABELS)

            img_cm = np.bincount(
                config.NUM_LABELS * label_flat + pred_flat,
                minlength=config.NUM_LABELS ** 2
            ).reshape(config.NUM_LABELS, config.NUM_LABELS)

            img_tp = np.diag(img_cm)
            img_fp = img_cm.sum(axis=0) - img_tp
            img_fn = img_cm.sum(axis=1) - img_tp

            img_iou_vals = img_tp / (img_tp + img_fp + img_fn + 1e-6)

            relevant_classes = [
                c for c in range(1, config.NUM_LABELS)
                if img_cm[c, :].sum() > 0 or img_cm[:, c].sum() > 0
            ]

            if relevant_classes:
                fluid_miou = np.mean(img_iou_vals[relevant_classes])
            else:
                fluid_miou = 1.0

            pathology_pixels = np.sum(labels > 0)

            class_ious_dict = {
                c: get_class_iou(labels, pred, c)
                for c in [1, 2, 3]
                if np.sum(labels == c) > 0
            }

            if pathology_pixels > 0:
                image_ious.append(
                    (
                        fluid_miou,
                        global_idx - 1,
                        orig_img,
                        labels,
                        pred,
                        class_ious_dict
                    )
                )

            if i in target_indices:
                c_id = [k for k, v in vis_indices.items() if v == i][0]
                pos = list(vis_indices.keys()).index(c_id)

                class_iou = get_class_iou(labels, pred, c_id)

                # Układ 3 kolumny zamiast 4 (bez aktywacji)
                plt.subplot(3, 3, pos * 3 + 1)
                plt.imshow(orig_img, cmap="gray")
                plt.title(f"OCT: {config.CLASS_NAMES[c_id]}")
                plt.axis("off")

                plt.subplot(3, 3, pos * 3 + 2)
                plt.imshow(
                    labels,
                    cmap="jet",
                    vmin=0,
                    vmax=config.NUM_LABELS - 1
                )
                plt.title(f"GT (px: {class_max_counts[c_id]})")
                plt.axis("off")

                plt.subplot(3, 3, pos * 3 + 3)
                plt.imshow(
                    pred,
                    cmap="jet",
                    vmin=0,
                    vmax=config.NUM_LABELS - 1
                )
                plt.title(f"Prediction (IoU: {class_iou:.2f})")
                plt.axis("off")

    vis_path = os.path.join(output_dir, "predictions.png")
    plt.tight_layout()
    plt.savefig(vis_path)
    plt.close()

    logging.info(f"Saved visualization to {vis_path}")

    failure_dir = os.path.join(output_dir, "failures")
    os.makedirs(failure_dir, exist_ok=True)

    image_ious.sort(key=lambda x: x[0])

    for rank, (iou, idx, img, gt, pr, _) in enumerate(image_ious[:5]):
        plt.figure(figsize=(12, 4))

        plt.subplot(1, 3, 1)
        plt.imshow(img, cmap="gray")
        plt.title(f"Worst {rank + 1} (mIoU: {iou:.3f})")
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.imshow(
            gt,
            cmap="jet",
            vmin=0,
            vmax=config.NUM_LABELS - 1
        )
        plt.title("Ground Truth")
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.imshow(
            pr,
            cmap="jet",
            vmin=0,
            vmax=config.NUM_LABELS - 1
        )
        plt.title("Prediction")
        plt.axis("off")

        plt.tight_layout()
        plt.savefig(
            os.path.join(
                failure_dir,
                f"failure_{rank + 1}_idx_{idx}.png"
            )
        )
        plt.close()

    logging.info(f"Saved 5 worst failure cases to {failure_dir}")

    save_additional_predictions(
        image_ious=image_ious,
        output_dir=output_dir
    )

    tp = np.diag(total_cm)
    fp = total_cm.sum(axis=0) - tp
    fn = total_cm.sum(axis=1) - tp

    metrics = {
        "class_ious": {},
        "class_dices": {},
        "class_hd95": {},
        "class_asd": {},
        "class_avg_regions_gt": {},
        "class_avg_regions_pred": {},
        "class_boundary_precision": {},
        "class_avg_pixel_area": {}
    }

    for c in range(config.NUM_LABELS):
        denominator_iou = tp[c] + fp[c] + fn[c]
        iou = tp[c] / denominator_iou if denominator_iou > 0 else 1.0

        denominator_dice = 2 * tp[c] + fp[c] + fn[c]
        dice = (2 * tp[c]) / denominator_dice if denominator_dice > 0 else 1.0

        metrics["class_ious"][c] = float(iou)
        metrics["class_dices"][c] = float(dice)

        if c in [1, 2, 3]:
            metrics["class_hd95"][c] = (
                float(np.mean(class_hd95_vals[c]))
                if class_hd95_vals[c]
                else 100.0
            )

            metrics["class_asd"][c] = (
                float(np.mean(class_asd_vals[c]))
                if class_asd_vals[c]
                else 50.0
            )

            metrics["class_avg_regions_gt"][c] = (
                float(np.mean(class_region_counts_gt[c]))
                if class_region_counts_gt[c]
                else 0.0
            )

            metrics["class_avg_regions_pred"][c] = (
                float(np.mean(class_region_counts_pred[c]))
                if class_region_counts_pred[c]
                else 0.0
            )

            metrics["class_boundary_precision"][c] = (
                float(np.mean(class_boundary_diffs[c]))
                if class_boundary_diffs[c]
                else 0.0
            )

            metrics["class_avg_pixel_area"][c] = (
                float(np.mean(class_pixel_areas_gt[c]))
                if class_pixel_areas_gt[c]
                else 0.0
            )

    metrics["mIoU"] = float(np.mean(list(metrics["class_ious"].values())))
    metrics["mDice"] = float(np.mean(list(metrics["class_dices"].values())))
    metrics["mHD95"] = float(np.mean(list(metrics["class_hd95"].values())))
    metrics["mASD"] = float(np.mean(list(metrics["class_asd"].values())))

    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    m = evaluate_model()
    print(m)