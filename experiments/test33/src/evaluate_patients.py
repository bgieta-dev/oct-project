"""Per-patient evaluation: `predict` writes patient_counts.csv, `report` compares several of them."""
import argparse
import csv
import logging
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from tqdm import tqdm

from octseg.config import CONFIG_DIR, ROOT, Config, load_config, save_config
from octseg.dataset import OCTDataset
from octseg.evaluate import postprocess_probs
from octseg.hybrid_inference import HybridInference
from octseg.model import build_processor, load_2d_model
from octseg.patient_stats import (
    FLUID_CLASSES,
    PatientConfusion,
    class_dice,
    device_of,
    fluid_dice,
    paired_bootstrap,
)
from octseg.postprocess import predict_logits, volumetric_consistency_filter
from octseg.runs import setup_logging
from octseg.splits import SPLIT_NAMES, load_splits, split_files
from octseg.volume_data import group_volumes

log = logging.getLogger(__name__)

FLUID_NAMES = {c: Config().CLASS_NAMES[c] for c in FLUID_CLASSES}
DICE_COLUMNS = (*FLUID_NAMES.values(), "Fluid")
NONE_IN_DATA = "none in data"


def set_irf_min_region_size(cfg: Config, size: int) -> None:
    """Gives IRF its own minimum region size; the other fluids keep MIN_REGION_SIZE."""
    cfg.CLASS_MIN_REGION_SIZES = {c: cfg.MIN_REGION_SIZE for c in range(1, cfg.NUM_LABELS)} | {1: size}


def single_model_segmenter(weights, cfg: Config):
    """Returns (processor, function mapping a dataset item to a label mask) for one multiclass 2D model."""
    model = load_2d_model(cfg, weights)

    def segment(item):
        pixel_values = item["pixel_values"][None].to(cfg.DEVICE)
        with torch.no_grad():
            logits = predict_logits(model, pixel_values, cfg.AUG_SIZE, cfg)
        return postprocess_probs(torch.softmax(logits, dim=1).cpu().numpy(), cfg)[0]

    return build_processor(cfg), segment


def hybrid_segmenter(base_weights, expert_weights, cfg: Config, expert_cfg: Config):
    """Same as `single_model_segmenter` for the base + IRF expert ensemble."""
    engine = HybridInference(base_weights, expert_weights, cfg, expert_cfg)
    return engine.processor, lambda item: engine.segment(item["orig_img"])


def predict_counts(cfg: Config, split: str, processor, segment) -> PatientConfusion:
    """Segments every volume of `split`, applies the 3D filter if enabled, and counts pixels per patient."""
    counts = PatientConfusion(cfg.NUM_LABELS)
    transform = A.Compose([A.Resize(height=cfg.AUG_SIZE[0], width=cfg.AUG_SIZE[1])])
    for record in tqdm(group_volumes(*split_files(cfg, split)), desc=f"Patients ({split})"):
        ds = OCTDataset(record.image_paths, record.mask_paths, processor, transform=transform, cfg=cfg)
        gts, preds = [], []
        for idx in range(len(ds)):
            item = ds[idx]
            gts.append(item["labels"].numpy().astype(np.uint8))
            preds.append(segment(item))
        volume = np.stack(preds)
        if cfg.USE_VOLUMETRIC_FILTER:
            volume = volumetric_consistency_filter(volume, min_slices=cfg.VOLUMETRIC_MIN_SLICES)
        counts.update(record.patient, np.stack(gts), volume)
    return counts


def split_of(patients) -> str:
    """Name of the frozen split made of exactly these patients; ValueError if there is none."""
    for name, members in zip(SPLIT_NAMES, load_splits(ROOT / "splits")):
        if set(members) == set(patients):
            return name
    raise ValueError(f"Patients do not form a complete train/val/test split: {sorted(patients)}")


def patient_rows(models: dict[str, PatientConfusion]) -> list[dict]:
    """One row per model and patient; a fluid absent from the ground truth has Dice None."""
    rows = []
    for model, confusion in models.items():
        for patient, cm in sorted(confusion.counts.items()):
            row = {"model": model, "scanner": device_of(patient), "patient": patient}
            row |= {name: class_dice(cm, c) for c, name in FLUID_NAMES.items()}
            row["Fluid"] = fluid_dice(cm)
            row |= {f"{name} px if absent": int(cm[:, c].sum()) if row[name] is None else None
                    for c, name in FLUID_NAMES.items()}
            rows.append(row)
    return rows


def scanner_rows(rows: list[dict]) -> list[dict]:
    """Mean Dice over the patients of each scanner, with the number of patients behind each mean."""
    result = []
    for scanner in sorted({r["scanner"] for r in rows}):
        for model in dict.fromkeys(r["model"] for r in rows):
            for metric in DICE_COLUMNS:
                values = [r[metric] for r in rows
                          if r["scanner"] == scanner and r["model"] == model and r[metric] is not None]
                result.append({"scanner": scanner, "model": model, "metric": metric,
                               "mean_dice": float(np.mean(values)) if values else NONE_IN_DATA,
                               "patients": len(values)})
    return result


def bootstrap_rows(models: dict[str, PatientConfusion]) -> list[dict]:
    """Paired bootstrap of fluid Dice for each model against the first one."""
    scores = {model: {p: fluid_dice(cm) for p, cm in confusion.counts.items()} for model, confusion in models.items()}
    reference, *others = scores
    rows = []
    for model in others:
        undefined = {p for m in (reference, model) for p, value in scores[m].items() if value is None}
        a, b = ({p: v for p, v in scores[m].items() if p not in undefined} for m in (reference, model))
        rows.append({"reference": reference, "model": model} | paired_bootstrap(a, b))
    return rows


def _write_csv(path: Path, split: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", *rows[0]])
        writer.writeheader()
        writer.writerows({"split": split} | row for row in rows)


def _markdown_table(header, rows) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines) + "\n"


def _markdown_report(split: str, patients: list[dict], scanners: list[dict], bootstrap: list[dict]) -> str:
    parts = [f"# Per-patient evaluation: {split} split\n", f"## Patients ({split})\n"]
    px_columns = [f"{name} px if absent" for name in FLUID_NAMES.values()]
    parts.append(_markdown_table(
        ["Model", "Scanner", "Patient", *DICE_COLUMNS, *px_columns],
        [[r["model"], r["scanner"], r["patient"],
          *(NONE_IN_DATA if r[m] is None else f"{r[m]:.4f}" for m in DICE_COLUMNS),
          *("-" if r[m] is None else r[m] for m in px_columns)] for r in patients],
    ))
    parts.append("`px if absent`: predicted pixels of a fluid that the patient's ground truth does not contain.\n")

    cells = {(r["scanner"], r["model"], r["metric"]):
             f"{r['mean_dice']:.4f} (n={r['patients']})" if r["patients"] else NONE_IN_DATA for r in scanners}
    models = list(dict.fromkeys(r["model"] for r in scanners))
    for scanner in dict.fromkeys(r["scanner"] for r in scanners):
        parts.append(f"## {scanner} ({split}): mean Dice over patients\n")
        parts.append(_markdown_table(["Model", *DICE_COLUMNS],
                                     [[m, *(cells[scanner, m, metric] for metric in DICE_COLUMNS)] for m in models]))

    parts.append(f"## Fluid Dice against {bootstrap[0]['reference']} ({split}): paired patient bootstrap\n")
    parts.append(_markdown_table(
        ["Model", "Mean difference", "95% CI", "Patients"],
        [[r["model"], f"{r['delta']:+.4f}", f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]", r["n"]] for r in bootstrap],
    ))
    return "\n".join(parts)


def write_report(models: dict[str, PatientConfusion], output_dir) -> str:
    """Writes report_<split>.md and the patients/scanners/bootstrap CSVs; returns the split name.

    Raises:
        ValueError: if a model does not cover one complete split or the models cover different splits.
    """
    splits = {model: split_of(confusion.counts) for model, confusion in models.items()}
    if len(set(splits.values())) != 1:
        raise ValueError(f"Models cover different splits: {splits}")
    split = next(iter(splits.values()))
    patients = patient_rows(models)
    scanners = scanner_rows(patients)
    bootstrap = bootstrap_rows(models)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / f"patients_{split}.csv", split, patients)
    _write_csv(output_dir / f"scanners_{split}.csv", split, scanners)
    _write_csv(output_dir / f"bootstrap_{split}.csv", split, bootstrap)
    (output_dir / f"report_{split}.md").write_text(_markdown_report(split, patients, scanners, bootstrap))
    return split


def _run_predict(args, parser) -> None:
    hybrid = args.base_weights is not None and args.expert_weights is not None
    if hybrid == (args.weights is not None) or (args.base_weights is None) != (args.expert_weights is None):
        parser.error("predict needs either --weights or both --base-weights and --expert-weights")
    if hybrid and args.irf_min_region_size is not None:
        parser.error("--irf-min-region-size is for --weights; the hybrid reads HYBRID_IRF_MIN_REGION_SIZE")

    cfg = load_config(args.config)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(str(output_dir), "evaluate_patients.log")
    if args.irf_min_region_size is not None:
        set_irf_min_region_size(cfg, args.irf_min_region_size)
    save_config(cfg, output_dir / "config.yaml")
    if hybrid:
        expert_cfg = load_config(args.expert_config)
        save_config(expert_cfg, output_dir / "expert_config.yaml")
        processor, segment = hybrid_segmenter(args.base_weights, args.expert_weights, cfg, expert_cfg)
    else:
        processor, segment = single_model_segmenter(args.weights, cfg)

    counts = predict_counts(cfg, args.split, processor, segment)
    counts.save_csv(output_dir / "patient_counts.csv")
    pooled = sum(counts.counts.values())
    log.info(f"Split: {args.split} | patients: {len(counts.counts)} | pooled Dice: "
             + ", ".join(f"{name} {class_dice(pooled, c)}" for c, name in FLUID_NAMES.items()))


def _run_report(args, parser) -> None:
    named = dict(item.partition("=")[::2] for item in args.counts)
    if len(named) != len(args.counts) or len(named) < 2 or not all(named.values()):
        parser.error("report needs at least two --counts entries NAME=PATH with distinct names")
    split = write_report({name: PatientConfusion.load_csv(path) for name, path in named.items()}, args.output)
    print(f"Wrote {split} report to {args.output}")


def main():
    parser = argparse.ArgumentParser(description="Per-patient evaluation and per-scanner comparison")
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser("predict", help="segment one split and write patient_counts.csv")
    predict.add_argument("--config", default=None, help="Model YAML config (default: configs/base.yaml)")
    predict.add_argument("--weights", help="Single multiclass 2D checkpoint")
    predict.add_argument("--base-weights", help="Hybrid: base checkpoint")
    predict.add_argument("--expert-config", default=str(CONFIG_DIR / "irf_expert.yaml"), help="Hybrid: IRF expert config")
    predict.add_argument("--expert-weights", help="Hybrid: IRF expert checkpoint")
    predict.add_argument("--irf-min-region-size", type=int, default=None,
                         help="Single model: minimum IRF region in pixels (12 matches the hybrid; default: MIN_REGION_SIZE)")
    predict.add_argument("--split", choices=("val", "test"), required=True)
    predict.add_argument("--output", required=True, help="Output directory")
    predict.set_defaults(run=_run_predict)

    report = commands.add_parser("report", help="compare two or more patient_counts.csv files")
    report.add_argument("--counts", nargs="+", required=True, metavar="NAME=PATH", help="The first model is the reference")
    report.add_argument("--output", required=True, help="Output directory")
    report.set_defaults(run=_run_report)

    args = parser.parse_args()
    args.run(args, parser)


if __name__ == "__main__":
    main()
