import os
import torch
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
from PIL import Image
import albumentations as A
import segmentation_models_pytorch as smp

from dataset import OCTDataset
import config
from utils import get_stratified_splits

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


def normalize_heatmap(heatmap):
    heatmap = heatmap - heatmap.min()
    heatmap = heatmap / (heatmap.max() + 1e-8)
    return heatmap


def overlay_heatmap_on_image(image, heatmap):
    heatmap = normalize_heatmap(heatmap)
    heatmap_resized = cv2.resize(
        heatmap,
        (config.AUG_SIZE[1], config.AUG_SIZE[0])
    )

    heatmap_color = cv2.applyColorMap(
        np.uint8(255 * heatmap_resized),
        cv2.COLORMAP_JET
    )

    if image.max() <= 1.0:
        image_uint8 = np.uint8(image * 255)
    else:
        image_uint8 = np.uint8(image)

    if image_uint8.ndim == 2:
        image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_GRAY2BGR)
    else:
        image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)

    overlay = cv2.addWeighted(
        image_bgr,
        0.6,
        heatmap_color,
        0.4,
        0
    )

    return overlay


def save_gt_overlay(image, labels, output_dir, target_idx, class_label):
    gt_norm = np.uint8(labels * 60)
    gt_color = cv2.applyColorMap(gt_norm, cv2.COLORMAP_JET)
    gt_color[labels == 0] = 0

    if image.max() <= 1.0:
        image_uint8 = np.uint8(image * 255)
    else:
        image_uint8 = np.uint8(image)

    if image_uint8.ndim == 2:
        image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_GRAY2BGR)
    else:
        image_bgr = cv2.cvtColor(image_uint8, cv2.COLOR_RGB2BGR)

    gt_overlay = cv2.addWeighted(
        image_bgr,
        0.5,
        gt_color,
        0.5,
        0
    )

    cv2.imwrite(
        os.path.join(
            output_dir,
            f"act_idx{target_idx}_{class_label}_GT_OVERLAY.png"
        ),
        gt_overlay
    )

    cv2.imwrite(
        os.path.join(
            output_dir,
            f"act_idx{target_idx}_{class_label}_GT_MASK.png"
        ),
        gt_color
    )


def generate_activation_maps(
    model_path="best_model.pth",
    output_dir="activation_results"
):
    os.makedirs(output_dir, exist_ok=True)

    device = config.DEVICE

    print(f"Loading UNet model for activation visualization: {model_path}")

    model = build_model()

    try:
        state_dict = torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
        model.load_state_dict(state_dict, strict=True)
        print(f"Loaded weights from {model_path}")
    except Exception as e:
        print(f"Warning: could not load weights: {e}")
        print("Using randomly initialized model. Results may be meaningless.")

    model.to(device)
    model.eval()

    layers_to_hook = {
        "layer1": model.encoder.layer1,
        "layer2": model.encoder.layer2,
        "layer3": model.encoder.layer3,
        "layer4": model.encoder.layer4,
    }

    activations = {}

    def get_hook(name):
        def hook(module, input, output):
            activations[name] = output.detach()
        return hook

    hooks = []

    for name, layer in layers_to_hook.items():
        hooks.append(layer.register_forward_hook(get_hook(name)))

    all_files = sorted(os.listdir(config.IMG_DIR))

    if not os.path.exists("test_patients.txt"):
        _, _, test_patients = get_stratified_splits(all_files)
    else:
        with open("test_patients.txt", "r") as f:
            test_patients = f.read().splitlines()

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

    print("Scanning for slices with significant pathology for visualization...")

    vis_indices = {}
    class_max_counts = {1: 0, 2: 0, 3: 0}

    for idx, mask_path in enumerate(test_masks):
        mask = np.array(Image.open(mask_path))

        for c in [1, 2, 3]:
            count = np.sum(mask == c)

            if count > class_max_counts[c]:
                class_max_counts[c] = count
                vis_indices[c] = idx

    target_indices = sorted(list(set(vis_indices.values())))

    print(f"Targeting indices: {target_indices}")

    val_transform = A.Compose([
        A.Resize(
            height=config.AUG_SIZE[0],
            width=config.AUG_SIZE[1]
        )
    ])

    dataset = OCTDataset(
        test_imgs,
        test_masks,
        transform=val_transform,
        use_25d=getattr(config, "USE_25D", False)
    )

    print("Generating activation maps...")

    with torch.no_grad():
        for target_idx in target_indices:
            batch = dataset[target_idx]

            image = batch["image"].unsqueeze(0).to(device)
            labels = batch["mask"].numpy()

            orig_img = batch["image"].numpy()

            if orig_img.shape[0] == 1:
                vis_img = orig_img[0]
            else:
                # for future 2.5D: use central slice
                vis_idx = 1 if getattr(config, "USE_25D", False) else 0
                vis_img = orig_img[vis_idx]

            px_count = np.sum(labels > 0)

            class_label = "unknown"
            for c, idx in vis_indices.items():
                if idx == target_idx:
                    class_label = config.CLASS_NAMES[c]

            print(
                f"-> Generating maps for {class_label} "
                f"(Index {target_idx}, Pathology pixels: {px_count})"
            )

            activations.clear()

            _ = model(image)

            for layer_name, activation in activations.items():
                # activation shape: [1, C, H, W]
                act = activation[0]

                # Average over channels
                heatmap = torch.mean(act, dim=0).cpu().numpy()

                overlay = overlay_heatmap_on_image(
                    vis_img,
                    heatmap
                )

                filename = (
                    f"act_idx{target_idx}_"
                    f"{class_label}_"
                    f"{layer_name}.png"
                )

                cv2.imwrite(
                    os.path.join(output_dir, filename),
                    overlay
                )

            save_gt_overlay(
                vis_img,
                labels,
                output_dir,
                target_idx,
                class_label
            )

    for hook in hooks:
        hook.remove()

    print(f"Done! Results saved in {output_dir}/")


if __name__ == "__main__":
    generate_activation_maps()