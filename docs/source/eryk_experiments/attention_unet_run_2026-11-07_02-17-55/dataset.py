import os
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from typing import List, Dict, Any
import config


class OCTDataset(Dataset):
    """
    Dataset for UNet / segmentation_models_pytorch.

    2D:
        image: [1, H, W]
        mask:  [H, W]

    Classes:
        0 = Background
        1 = IRF
        2 = SRF
        3 = PED
    """

    def __init__(
        self,
        image_paths: List[str],
        mask_paths: List[str],
        transform: Any = None,
        use_25d: bool = False
    ):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.use_25d = use_25d

    def __len__(self):
        return len(self.image_paths)

    def normalize_1_99(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float32)
        p1, p99 = np.percentile(image, (1, 99))
        image = np.clip(image, p1, p99)
        image = (image - p1) / (p99 - p1 + 1e-8)
        image = (image * 255).astype(np.uint8)
        return image

    def load_single_image(self, img_path: str) -> np.ndarray:
        image = Image.open(img_path).convert("L")
        image = np.array(image)
        image = self.normalize_1_99(image)
        image = np.expand_dims(image, axis=-1)
        return image

    def load_25d_image(self, img_path: str) -> np.ndarray:
        dir_path = os.path.dirname(img_path)
        base_name = os.path.basename(img_path)

        prefix = "_".join(base_name.split("_")[:-1])
        idx_str = base_name.split("_")[-1].split(".")[0]
        curr_idx = int(idx_str)
        ext = base_name.split(".")[-1]

        center_pil = Image.open(img_path).convert("L")
        center_np = self.normalize_1_99(np.array(center_pil))

        # Dynamicznie ustalamy zakres offsetów na podstawie config.IN_CHANNELS
        num_ch = getattr(config, "IN_CHANNELS", 3)
        radius = num_ch // 2
        offsets = range(-radius, radius + 1)  # np. dla 3 -> [-1, 0, 1], dla 5 -> [-2, -1, 0, 1, 2]

        slices = []

        for offset in offsets:
            neighbor_idx = curr_idx + offset
            neighbor_path = os.path.join(
                dir_path,
                f"{prefix}_{neighbor_idx:03d}.{ext}"
            )

            if os.path.exists(neighbor_path):
                img = Image.open(neighbor_path).convert("L")

                if img.size != center_pil.size:
                    img = img.resize(center_pil.size, Image.BILINEAR)

                img_np = self.normalize_1_99(np.array(img))
            else:
                # Jeśli sąsiad nie istnieje (np. brzeg objętości), powielamy klatkę środkową
                img_np = center_np

            slices.append(img_np)

        return np.stack(slices, axis=-1)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path = self.image_paths[idx]
        mask_path = self.mask_paths[idx]

        # Używamy config.IN_CHANNELS do rozróżnienia trybu
        use_25d_flag = getattr(config, "IN_CHANNELS", 1) > 1

        if use_25d_flag:
            image = self.load_25d_image(img_path)
        else:
            image = self.load_single_image(img_path)

        mask = np.array(Image.open(mask_path)).astype(np.int64)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image = augmented["image"]
            mask = augmented["mask"]

        image = image.astype(np.float32) / 255.0

        if image.ndim == 2:
            image = np.expand_dims(image, axis=-1)

        image = torch.from_numpy(image).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).long()

        return {
            "image": image,
            "mask": mask,
            "orig_img": img_path
        }