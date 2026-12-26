"""Calibrates and evaluates the fusion of three binary fluid experts.

    python -m octseg.evaluate_experts calibrate --irf-weights I --srf-weights S --ped-weights P
    python -m octseg.evaluate_experts evaluate --split test --calibration calibration.yaml --mode calibrated raw ...
"""
import argparse
import logging
from pathlib import Path

import albumentations as A
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

from octseg.config import CONFIG_DIR, load_config, save_config
from octseg.dataset import OCTDataset
from octseg.expert_fusion import (
    FLUID_CLASSES, MODES, THRESHOLD, OverlapStats, PlattScaling, calibrate_experts, clean_volume, fuse, fusion_scores,
)
from octseg.metrics import SegmentationMetrics, save_metrics_yaml
from octseg.model import build_processor, load_2d_model, load_segformer
from octseg.patient_stats import PatientConfusion
from octseg.postprocess import predict_logits
from octseg.runs import make_run_dir, setup_logging
from octseg.splits import split_files
from octseg.volume_data import group_volumes

log = logging.getLogger(__name__)

EXPERT_NAMES = {1: "irf", 2: "srf", 3: "ped"}


def check_experts(cfg, expert_cfgs):
    """Raises ValueError unless each expert is a binary SegFormer for its class and all share the input of `cfg`."""
    for c, expert_cfg in expert_cfgs.items():
        if (expert_cfg.ARCH, expert_cfg.NUM_LABELS, expert_cfg.TARGET_CLASS) != ("segformer", 2, c):
            raise ValueError(f"{EXPERT_NAMES[c]} expert must be a 2-class segformer with TARGET_CLASS {c}")
        for key in ("USE_25D", "NEIGHBOR_OFFSET"):
            if getattr(expert_cfg, key) != getattr(cfg, key):
                raise ValueError(f"{EXPERT_NAMES[c]} expert has {key}={getattr(expert_cfg, key)}, "
                                 f"the fusion config has {getattr(cfg, key)}; all models receive the same image")


class ExpertEnsemble:
    """Three binary experts and, for "base_average", the multi-class base model."""

    def __init__(self, cfg, expert_cfgs, expert_weights, base_weights=None):
        check_experts(cfg, expert_cfgs)
        self.cfg, self.expert_cfgs = cfg, expert_cfgs
        self.experts = {c: load_segformer(expert_cfgs[c], expert_weights[c]) for c in FLUID_CLASSES}
        self.base = load_2d_model(cfg, base_weights) if base_weights else None
        self.processor = build_processor(cfg)

    @torch.no_grad()
    def predict(self, image_np):
        """Returns (expert logit(p) maps [3, H, W], base softmax [4, H, W] or None) for one [H, W, 3] image."""
        pixel_values = self.processor(images=image_np, return_tensors="pt").pixel_values.to(self.cfg.DEVICE)
        size = image_np.shape[:2]
        logits = []
        for c in FLUID_CLASSES:
            background, fluid = predict_logits(self.experts[c], pixel_values, size, self.expert_cfgs[c])[0]
            logits.append(fluid - background)
        base_probs = None
        if self.base is not None:
            base_probs = F.softmax(predict_logits(self.base, pixel_values, size, self.cfg), dim=1)[0].cpu().numpy()
        return torch.stack(logits).cpu().numpy().astype(np.float64), base_probs

    def volumes(self, split):
        """Yields (patient, iterator of (image, ground truth, expert logits, base softmax)) for each patient."""
        records = group_volumes(*split_files(self.cfg, split))
        transform = A.Compose([A.Resize(height=self.cfg.AUG_SIZE[0], width=self.cfg.AUG_SIZE[1])])
        for record in tqdm(records, desc=f"Three experts ({split})"):
            ds = OCTDataset(record.image_paths, record.mask_paths, self.processor, self.cfg, transform)
            yield record.patient, self._slices(ds)

    def _slices(self, ds):
        for i in range(len(ds)):
            item = ds[i]
            yield item["orig_img"], item["labels"].numpy().astype(np.uint8), *self.predict(item["orig_img"])


def calibrate(ensemble, expert_weights, output_dir):
    """Fits the Platt scalings on the validation split and writes calibration.yaml."""
    slices = (
        (patient, logits, gt)
        for patient, volume in ensemble.volumes("val")
        for _, gt, logits, _ in volume
    )
    experts = calibrate_experts(slices, ensemble.cfg.SPLIT_DIR)
    for c, values in experts.items():
        values["weights"] = str(expert_weights[c])
        log.info(f"{EXPERT_NAMES[c]}: a={values['a']:.4f} b={values['b']:.4f} | "
                 f"NLL {values['nll_before']:.5f} -> {values['nll_after']:.5f} | "
                 f"ECE {values['ece_before']:.5f} -> {values['ece_after']:.5f}")
    save_metrics_yaml({"split": "val", "experts": experts}, output_dir / "calibration.yaml")


def load_calibration(path):
    """Reads calibration.yaml into a dict class -> PlattScaling."""
    experts = yaml.safe_load(Path(path).read_text())["experts"]
    return {c: PlattScaling(experts[c]["a"], experts[c]["b"]) for c in FLUID_CLASSES}


def evaluate(ensemble, split, scalings, modes, output_dir):
    """Evaluates every mode in one pass and writes its results to ``output_dir/<mode>/``."""
    cfg = ensemble.cfg
    metrics = {m: SegmentationMetrics(cfg.NUM_LABELS, hd95_missing="skip", extended=True, cfg=cfg) for m in modes}
    patients = {m: PatientConfusion(cfg.NUM_LABELS) for m in modes}
    overlaps = {m: OverlapStats() for m in modes}

    for patient, volume in ensemble.volumes(split):
        images, gts, masks = [], [], {m: [] for m in modes}
        for image, gt, logits, base_probs in volume:
            images.append(image)
            gts.append(gt)
            for m in modes:
                scores = fusion_scores(m, logits, scalings, base_probs)
                mask = fuse(scores)
                overlaps[m].update(scores, mask)
                masks[m].append(mask)
        for m in modes:
            for image, gt, pred in zip(images, gts, clean_volume(masks[m], cfg)):
                metrics[m].update(gt, pred, image)
                patients[m].update(patient, gt, pred)

    for m in modes:
        mode_dir = output_dir / m
        mode_dir.mkdir(exist_ok=True)
        result, overlap = metrics[m].compute(), overlaps[m].compute()
        save_metrics_yaml(result, mode_dir / "metrics.yaml")
        patients[m].save_csv(mode_dir / "patient_counts.csv")
        save_metrics_yaml({"mode": m, "split": split, "threshold": THRESHOLD, **overlap}, mode_dir / "overlap.yaml")
        log.info(f"{m}: mIoU {result['mIoU']:.4f} | mDice {result['mDice']:.4f} | mHD95 {result['mHD95']:.2f} (skip) | "
                 f"contested {overlap['contested_share']:.4%} of fluid pixels")
        for c in FLUID_CLASSES:
            log.info(f"  {cfg.CLASS_NAMES[c]}: IoU {result['class_ious'][c]:.4f} | Dice {result['class_dices'][c]:.4f} | "
                     f"HD95 {result['class_hd95'][c]:.2f} | contested wins {overlap['contested_wins'][c]}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Calibration and evaluation of the three-expert fusion")
    commands = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=str(CONFIG_DIR / "three_experts.yaml"),
                        help="Fusion, clean-up and base-model YAML config")
    for name in EXPERT_NAMES.values():
        common.add_argument(f"--{name}-config", default=str(CONFIG_DIR / f"{name}_expert.yaml"))
        common.add_argument(f"--{name}-weights", required=True)
    common.add_argument("--output", default=None, help="Output directory (default: outputs/three_experts/<timestamp>_...)")

    commands.add_parser("calibrate", parents=[common], help="Fit Platt scaling on the validation split (no other split)")
    ev = commands.add_parser("evaluate", parents=[common], help="Evaluate one or more fusion modes in one pass")
    ev.add_argument("--split", choices=("val", "test"), required=True)
    ev.add_argument("--calibration", required=True, help="calibration.yaml written by `calibrate`")
    ev.add_argument("--mode", nargs="+", choices=MODES, default=["calibrated"])
    ev.add_argument("--base-weights", default=None, help="Base checkpoint; required by and only for base_average")
    args = parser.parse_args(argv)
    if args.command == "evaluate" and ("base_average" in args.mode) != (args.base_weights is not None):
        parser.error("--base-weights is required by --mode base_average and not used by the other modes")
    return args


def main():
    args = parse_args()
    evaluating = args.command == "evaluate"
    cfg = load_config(args.config)
    expert_cfgs = {c: load_config(getattr(args, f"{name}_config")) for c, name in EXPERT_NAMES.items()}
    expert_weights = {c: getattr(args, f"{name}_weights") for c, name in EXPERT_NAMES.items()}
    scalings = load_calibration(args.calibration) if evaluating else None

    output_dir = make_run_dir("three_experts", args.command, args.output)
    setup_logging(output_dir, f"{args.command}.log")
    log.info(f"Arguments: {vars(args)}")
    save_config(cfg, output_dir / "config.yaml")
    for c, name in EXPERT_NAMES.items():
        save_config(expert_cfgs[c], output_dir / f"{name}_expert_config.yaml")

    ensemble = ExpertEnsemble(cfg, expert_cfgs, expert_weights, args.base_weights if evaluating else None)
    if evaluating:
        evaluate(ensemble, args.split, scalings, list(dict.fromkeys(args.mode)), output_dir)
    else:
        calibrate(ensemble, expert_weights, output_dir)
    log.info(f"Results written to {output_dir}")


if __name__ == "__main__":
    main()
