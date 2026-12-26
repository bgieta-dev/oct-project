"""Compile every experiment result of the repository into CSV sheets.

Outputs (UTF-8, comma separated):

* ``docs/results/all_experiments.csv`` - one row per experiment / run record
* ``docs/results/benchmarks.csv`` - one row per benchmark run and mode

Sources: ``experiments/*/metrics.yaml`` and ``config.yaml``, the
``experiment.log`` files, ``experiments/series_*.md``, the index and sections of
``docs/EXPERIMENTS.md`` and git history (``experiments/test2`` ... ``test18``
live only in commit ``4657305``). Experiment ids follow the chronological
numbering of ``docs/results/test_numbering.csv``.
Nothing is estimated: a cell is empty when the sources do not contain a value.

Usage: ``python scripts/build_results_csv.py``
"""

from __future__ import annotations

import ast
import csv
import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"
EXPERIMENTS_MD = ROOT / "docs" / "EXPERIMENTS.md"
OUT_DIR = ROOT / "docs" / "results"
ALL_CSV = OUT_DIR / "all_experiments.csv"
BENCH_CSV = OUT_DIR / "benchmarks.csv"

OLD_HISTORY_REV = "4657305"
CALIBRATION_ID = "test26-calib"
CALIBRATION_SECTION = "test26-calibrated"
CLASS_KEYS = {0: "bg", 1: "irf", 2: "srf", 3: "ped"}
FUSION_ID = "test34"
FUSION_MODE = "calibrated"
FUSION_CLEANUP_COLUMNS = (
    "thr_irf",
    "thr_srf",
    "thr_ped",
    "min_region_size",
    "class_min_region_sizes",
    "irf_open",
    "ped_sharpen",
    "volumetric_filter",
    "volumetric_min_slices",
)

IDENTITY_COLUMNS = [
    "experiment",
    "kind",
    "status",
    "date",
    "gpu",
    "original_run",
    "arch",
    "model_name",
    "params_m",
    "config_file",
    "recipe_config",
]
HYPER_COLUMNS = [
    "lr",
    "weight_decay",
    "epochs_cfg",
    "epochs_logged",
    "warmup_epochs",
    "batch_size",
    "accum_steps",
    "use_25d",
    "dropout",
    "use_tversky",
    "use_focal_tversky",
    "focal_gamma",
    "tversky_alpha",
    "tversky_beta",
    "use_boundary_loss",
    "class_weights",
    "use_clahe",
    "use_sam",
    "sam_rho",
    "sam_adaptive",
    "lora_rank",
    "detail_branch",
    "tta_scales",
    "thr_irf",
    "thr_srf",
    "thr_ped",
    "min_region_size",
    "class_min_region_sizes",
    "irf_open",
    "ped_sharpen",
    "soft_crf",
    "volumetric_filter",
    "volumetric_min_slices",
    "hybrid_mode",
    "expert_model",
    "expert_epochs_cfg",
]
METRIC_COLUMNS = (
    ["miou", "mdice", "mhd95", "masd"]
    + [f"iou_{n}" for n in CLASS_KEYS.values()]
    + [f"dice_{n}" for n in CLASS_KEYS.values()]
    + [f"hd95_{n}" for n in ("irf", "srf", "ped")]
    + [f"asd_{n}" for n in ("irf", "srf", "ped")]
    + ["hd95_policy", "n_test_slices"]
)
TRAINING_COLUMNS = [
    "best_val_miou",
    "best_val_epoch",
    "peak_train_vram_mb",
    "expert_epochs_logged",
    "expert_best_val_miou",
    "expert_peak_train_vram_mb",
]
TAIL_COLUMNS = ["source", "notes"]
ALL_COLUMNS = (
    IDENTITY_COLUMNS + HYPER_COLUMNS + METRIC_COLUMNS + TRAINING_COLUMNS + TAIL_COLUMNS
)

BENCH_COLUMNS = [
    "benchmark_run",
    "date",
    "machine",
    "role",
    "device",
    "device_name",
    "torch_threads",
    "arch",
    "model_name",
    "params_m",
    "mode",
    "mean_ms",
    "median_ms",
    "p95_ms",
    "n",
    "warmup",
    "peak_vram_mb",
    "ms_per_bscan",
    "checkpoint",
    "expert_weights",
    "source",
]

CONFIG_MAP = {
    "lr": "LR",
    "weight_decay": "WEIGHT_DECAY",
    "epochs_cfg": "EPOCHS",
    "warmup_epochs": "WARMUP_EPOCHS",
    "batch_size": "BATCH_SIZE",
    "accum_steps": "ACCUMULATION_STEPS",
    "use_25d": "USE_25D",
    "dropout": "DROPOUT_RATE",
    "use_tversky": "USE_TVERSKY",
    "use_focal_tversky": "USE_FOCAL_TVERSKY",
    "focal_gamma": "FOCAL_GAMMA",
    "tversky_alpha": "TVERSKY_ALPHA",
    "tversky_beta": "TVERSKY_BETA",
    "use_boundary_loss": "USE_BOUNDARY_LOSS",
    "class_weights": "CLASS_WEIGHTS",
    "use_clahe": "USE_CLAHE",
    "use_sam": "USE_SAM",
    "sam_rho": "SAM_RHO",
    "sam_adaptive": "SAM_ADAPTIVE",
    "lora_rank": "RETFOUND_LORA_RANK",
    "detail_branch": "RETFOUND_DETAIL_BRANCH",
    "tta_scales": "TTA_SCALES",
    "min_region_size": "MIN_REGION_SIZE",
    "class_min_region_sizes": "CLASS_MIN_REGION_SIZES",
    "irf_open": "IRF_OPEN",
    "ped_sharpen": "PED_SHARPEN_FACTOR",
    "soft_crf": "USE_SOFT_CRF",
    "volumetric_filter": "USE_VOLUMETRIC_FILTER",
    "volumetric_min_slices": "VOLUMETRIC_MIN_SLICES",
    "arch": "ARCH",
    "model_name": "MODEL_NAME",
}
LORA_ARCHES = ("retfound",)

RENUMBERED_FROM = {
    "test20": ("test19", "lab PC"),
    "test21": ("test20", "lab PC"),
    "test22": ("test21", "lab PC"),
    "test23": ("test22", "lab PC"),
    "test24": ("test20", "P100"),
    "test25": ("test21", "P100"),
    "test26": ("test22", "P100"),
    "test27": ("test23", "P100"),
    "test28": ("test24", "P100"),
}

EXTRA_NOTES = {
    "test27": (
        "evaluated by experiments/test27/eval_standalone.log (training log "
        "stops after epoch 25 without a Final line)"
    ),
    "test28": "expert reused from the test26 hybrid run, not retrained",
    "test29": (
        "expert trained by train_expert (expert/experiment.log), val sweep and "
        "test evaluation run separately (sweep/sweep.log, hybrid_eval.log); GPU "
        "RTX 3060 is not in the logs (docs/EXPERIMENTS.md)"
    ),
    "test32": (
        "promoted on zueps as experiments/swin-unetr-3d; second of two runs of "
        "the same config and seed with identical metrics (docs/EXPERIMENTS.md); "
        "validated every 10 epochs; the 3D model ignores USE_25D and TTA_SCALES"
    ),
    "test33": (
        "2D ablation of test20: NEIGHBOR_OFFSET 0 repeats the centre slice in "
        "all three channels (config.yaml has USE_25D: true)"
    ),
    FUSION_ID: (
        "calibrated fusion of three binary experts, the pre-registered main "
        "result; the other two modes are in experiments/test34/test/base_average "
        "(mean with base test24) and experiments/test34/test/raw (ablation without "
        "calibration); training settings are listed where the three experts agree; "
        "thresholds apply to calibrated confidence; minimum IRF region 12 px; GPU "
        "is not in the logs (docs/EXPERIMENTS.md)"
    ),
    CALIBRATION_ID: (
        "metrics taken from the EXPERIMENTS.md section, which quotes the "
        "2026-12-25 RTX 3060 re-evaluation "
        "(experiments/reproduction_rtx3060/test26-calibrated/metrics.yaml); "
        "config = test26 hybrid overridden by configs/calibrated_hybrid.yaml"
    ),
    "test11-gold": "index name of the golden run; checkpoint kept on lab PC",
    "test12": (
        "no Final lines in the log: metrics parsed from the result dict printed "
        "at the end of experiment.log (index lists only log + metrics.png)"
    ),
}


@dataclass(frozen=True)
class Source:
    """Read-only file view of the working tree or of one git revision."""

    rev: str | None = None

    def text(self, rel: str) -> str | None:
        """Return file text or ``None`` when the path does not exist."""
        if self.rev is None:
            path = ROOT / rel
            return path.read_text(encoding="utf-8") if path.is_file() else None
        proc = subprocess.run(
            ["git", "show", f"{self.rev}:{rel}"],
            cwd=ROOT,
            capture_output=True,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout.decode("utf-8", errors="replace")

    def label(self, rel: str) -> str:
        """Return a citation of the file for the ``source`` column."""
        return rel if self.rev is None else f"git:{self.rev}:{rel}"


def fmt(value: object) -> str:
    """Render a cell value; ``None`` becomes an empty cell."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, separators=(",", ":"), sort_keys=False)
    return str(value)


def parse_old_config(text: str) -> dict[str, object]:
    """Parse the ``NAME = literal`` assignments of a legacy ``config.py``."""
    values: dict[str, object] = {}
    for match in re.finditer(r"^([A-Z][A-Z0-9_]+)\s*=\s*(.+?)\s*$", text, re.M):
        name, raw = match.groups()
        raw = re.sub(r"\s+#.*$", "", raw)
        try:
            values[name] = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            continue
    return values


def parse_series(directory: Path) -> dict[str, tuple[str, str]]:
    """Map experiment name to ``(config, status)`` from ``series_*.md`` tables."""
    series: dict[str, tuple[str, str]] = {}
    for path in sorted(directory.glob("series_*.md")):
        for line in path.read_text(encoding="utf-8").splitlines():
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) >= 3 and re.fullmatch(r"test[\w-]+", cells[0]):
                series[cells[0]] = (cells[1], cells[2])
    return series


def parse_index(text: str) -> list[dict[str, str]]:
    """Return the rows of the ``## Index`` table of ``docs/EXPERIMENTS.md``."""
    block = re.search(r"^## Index\n(.*?)^## ", text, re.M | re.S)
    if block is None:
        raise SystemExit("EXPERIMENTS.md has no '## Index' section")
    rows = []
    for line in block.group(1).splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"test[\w-]+", cells[0]):
            rows.append(
                {
                    "dir": cells[0],
                    "original_run": cells[1],
                    "backbone": cells[2],
                    "final": cells[3],
                }
            )
    return rows


def md_section(text: str, name: str) -> str | None:
    """Return the body of the ``## <name>`` section of EXPERIMENTS.md."""
    match = re.search(
        rf"^## {re.escape(name)}\b[^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S
    )
    if match is None:
        return None
    return match.group(0)


def parse_md_metrics(section: str) -> dict[str, object]:
    """Extract overall and per-class numbers from a results section."""
    metrics: dict[str, object] = {}
    overall = re.search(r"Overall:\s*(.+)", section)
    if overall:
        line = overall.group(1)
        for key, label in (
            ("mIoU", "mIoU"),
            ("mDice", "mDice"),
            ("mHD95", "mHD95"),
            ("mASD", "mASD"),
        ):
            hit = re.search(rf"{label}[:\s*]*([\d.]+)", line)
            if hit:
                metrics[key] = float(hit.group(1))
    classes: dict[str, dict[int, float]] = {
        "class_ious": {},
        "class_dices": {},
        "class_hd95": {},
        "class_asd": {},
    }
    for match in re.finditer(r"^\* Class (\d) \([^)]*\):(.*)$", section, re.M):
        index, rest = int(match.group(1)), match.group(2)
        for key, label in (
            ("class_ious", "IoU"),
            ("class_dices", "Dice"),
            ("class_hd95", "HD95"),
            ("class_asd", "ASD"),
        ):
            hit = re.search(rf"{label}[:\s*]*([\d.]+)", rest)
            if hit:
                classes[key][index] = float(hit.group(1))
    metrics.update({k: v for k, v in classes.items() if v})
    return metrics


FINAL_RE = re.compile(r"Final mIoU: ([\d.]+) \| Final mDice: ([\d.]+)")
FINAL_HD_RE = re.compile(r"Final mHD95: ([\d.]+) \| Final mASD: ([\d.]+)")
CLASS_RE = re.compile(
    r"Class (\d) \(\w+\) \| IoU: ([\d.]+) \| Dice: ([\d.]+) \| HD95: ([\d.]+)"
    r"(?: \| ASD: ([\d.]+))?"
)
PARAMS_RE = re.compile(r"Model Parameters: ([\d.]+)M")
EPOCH_RE = re.compile(r"Epoch (\d+) \| Loss: [\d.]+ \| mIoU: ([\d.]+)")
EVAL_N_RE = re.compile(r"(?:Evaluating|Testing) [^\n]*?(\d+) (?:slices|images)")
DEVICE_RE = re.compile(r"Device: (.+?)\s*$", re.M)
VRAM_RE = re.compile(r"Peak training VRAM: (\d+) MB")
DICT_RE = re.compile(r"^\{'params'.*\}$", re.M)
FIRST_DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}) ", re.M)


def parse_log_metrics(log: str) -> dict[str, object]:
    """Extract final metrics from the first ``Final`` block of a run log."""
    metrics: dict[str, object] = {}
    final = FINAL_RE.search(log)
    if final is None:
        return metrics
    metrics["mIoU"], metrics["mDice"] = final.groups()
    tail = log[final.end() :]
    hd = FINAL_HD_RE.search(tail)
    if hd:
        metrics["mHD95"], metrics["mASD"] = hd.groups()
    params = PARAMS_RE.search(tail)
    if params:
        metrics["params"] = params.group(1)
    classes: dict[str, dict[int, str]] = {
        "class_ious": {},
        "class_dices": {},
        "class_hd95": {},
        "class_asd": {},
    }
    for match in CLASS_RE.finditer(tail):
        index = int(match.group(1))
        for key, value in zip(classes, match.groups()[1:]):
            if value is not None:
                classes[key][index] = value
    metrics.update({k: v for k, v in classes.items() if v})
    return metrics


def parse_log_dict(log: str) -> dict[str, object]:
    """Parse the ``{'params': ..., 'mIoU': np.float64(..)}`` dict printed by test12."""
    hit = DICT_RE.search(log)
    if hit is None:
        return {}
    cleaned = re.sub(r"np\.float64\(([^)]*)\)", r"\1", hit.group(0))
    return ast.literal_eval(cleaned)


def parse_epochs(log: str) -> tuple[int | None, float | None, int | None]:
    """Return the last logged epoch, best validation mIoU and its epoch."""
    rows = [(int(e), float(m)) for e, m in EPOCH_RE.findall(log)]
    if not rows:
        return None, None, None
    best_epoch, best = max(rows, key=lambda r: r[1])
    return rows[-1][0], best, best_epoch


def error_summary(log: str) -> str | None:
    """Describe a crash found in a run log, or ``None`` for a clean run."""
    if "CRITICAL ERROR during training" in log:
        phase = "training"
    elif "ERROR during evaluation" in log:
        phase = "evaluation"
    else:
        return None
    errors = re.findall(r"^(\w+Error: .+)$", log, re.M)
    detail = errors[-1].strip() if errors else "see experiment.log"
    return f"{phase} crashed: {detail}"


def split_thresholds(cfg: dict[str, object]) -> dict[str, object]:
    """Return per-class threshold columns from ``CLASS_THRESHOLDS``."""
    raw = cfg.get("CLASS_THRESHOLDS")
    if not isinstance(raw, dict):
        return {}
    by_int = {int(k): v for k, v in raw.items()}
    return {
        "thr_irf": by_int.get(1),
        "thr_srf": by_int.get(2),
        "thr_ped": by_int.get(3),
    }


def classify_machine(device: object, device_name: object) -> tuple[str, str]:
    """Return ``(machine, role)``: the RTX 3060 lab PC is the primary machine."""
    name = str(device_name or "").lower()
    if "3060" in name:
        return "rtx3060", "primary"
    if "p100" in name:
        return "p100", "supplementary"
    if str(device) == "cpu":
        return "cpu_host", "supplementary"
    return "", "supplementary"


def metric_cells(metrics: dict[str, object]) -> dict[str, object]:
    """Flatten a metrics dict into the metric columns."""
    cells: dict[str, object] = {
        "miou": metrics.get("mIoU"),
        "mdice": metrics.get("mDice"),
        "mhd95": metrics.get("mHD95"),
        "masd": metrics.get("mASD"),
        "hd95_policy": metrics.get("hd95_missing"),
    }
    for key, prefix in (("class_ious", "iou"), ("class_dices", "dice")):
        for index, name in CLASS_KEYS.items():
            cells[f"{prefix}_{name}"] = metrics.get(key, {}).get(index)
    for key, prefix in (("class_hd95", "hd95"), ("class_asd", "asd")):
        for index, name in CLASS_KEYS.items():
            if index:
                cells[f"{prefix}_{name}"] = metrics.get(key, {}).get(index)
    return cells


def config_cells(cfg: dict[str, object]) -> dict[str, object]:
    """Flatten a config dict into the hyperparameter columns.

    ``NEIGHBOR_OFFSET: 0`` repeats the centre slice, so it counts as 2D input.
    """
    cells = {col: cfg.get(key) for col, key in CONFIG_MAP.items()}
    if cfg.get("NEIGHBOR_OFFSET") == 0:
        cells["use_25d"] = False
    cells.update(split_thresholds(cfg))
    if cfg.get("ARCH") not in LORA_ARCHES:
        cells["lora_rank"] = None
        cells["detail_branch"] = None
    if "ARCH" not in cfg and "MODEL_NAME" in cfg:
        cells["arch"] = "segformer"
    return cells


class RunLoader:
    """Build result records for run directories from a working tree or a rev."""

    def __init__(self, source: Source, series: dict[str, tuple[str, str]]):
        self.source = source
        self.series = series

    def config(self, directory: str) -> tuple[dict[str, object], str | None]:
        """Return the run config dict and the cited config file."""
        rel_yaml = f"experiments/{directory}/config.yaml"
        text = self.source.text(rel_yaml)
        if text is not None:
            return yaml.safe_load(text) or {}, self.source.label(rel_yaml)
        rel_py = f"experiments/{directory}/config.py"
        text = self.source.text(rel_py)
        if text is not None:
            return parse_old_config(text), self.source.label(rel_py)
        return {}, None

    def load(
        self,
        directory: str,
        experiment: str,
        notes: list[str],
        original_run: str,
        md_text: str,
    ) -> dict[str, object]:
        """Load one run directory into a CSV record."""
        src = self.source
        base = f"experiments/{directory}"
        cfg, config_file = self.config(directory)
        log = src.text(f"{base}/experiment.log") or ""
        if "MODEL_NAME" not in cfg:
            logged = re.search(r"Config: MODEL_NAME=(\S+?),", log)
            if logged:
                cfg = {**cfg, "MODEL_NAME": logged.group(1)}
                notes.append("model name taken from the Config line of experiment.log")
        sources = []
        if config_file:
            sources.append(config_file)
        if log:
            sources.append(src.label(f"{base}/experiment.log"))

        series_cfg, series_status = self.series.get(directory, (None, None))
        crash = error_summary(log)
        failed = crash is not None or series_status == "FAILED"

        metrics: dict[str, object] = {}
        yaml_text = src.text(f"{base}/metrics.yaml")
        if not failed and yaml_text is not None:
            metrics = yaml.safe_load(yaml_text) or {}
            sources.append(src.label(f"{base}/metrics.yaml"))
        elif not failed:
            metrics = parse_log_metrics(log)
            if not metrics:
                metrics = parse_log_dict(log)
                if metrics:
                    notes.append(EXTRA_NOTES["test12"])
        if failed and crash:
            notes.append(crash)

        epochs, best_val, best_epoch = parse_epochs(log)
        stop = re.search(r"Early stopping triggered after (\d+) epochs", log)
        if stop:
            notes.append(f"early stopping after {stop.group(1)} epochs")
        cfg_epochs = cfg.get("EPOCHS")
        if epochs and cfg_epochs and epochs != cfg_epochs and not stop and not failed:
            notes.append(f"{epochs} epochs logged vs EPOCHS={cfg_epochs} in config")

        hybrid = not failed and src.text(f"{base}/expert_config.yaml") is not None
        expert_cfg: dict[str, object] = {}
        if hybrid:
            expert_cfg = yaml.safe_load(src.text(f"{base}/expert_config.yaml")) or {}
            sources.append(src.label(f"{base}/expert_config.yaml"))
        mode = cfg.get("HYBRID_ENSEMBLE_MODE") if hybrid else None
        sweep = src.text(f"{base}/sweep.yaml") if hybrid else None
        if sweep:
            best = (yaml.safe_load(sweep) or {}).get("best") or {}
            mode = best.get("params", {}).get("ensemble_mode", mode)
            sources.append(src.label(f"{base}/sweep.yaml"))

        record: dict[str, object] = {
            "experiment": experiment,
            "kind": "hybrid" if hybrid else "train",
            "status": "FAILED" if failed else "ok",
            "original_run": original_run,
            "recipe_config": series_cfg,
            "config_file": config_file,
            "epochs_logged": epochs,
            "hybrid_mode": mode,
            "expert_model": expert_cfg.get("MODEL_NAME"),
            "expert_epochs_cfg": expert_cfg.get("EPOCHS"),
        }
        record.update(config_cells(cfg))
        record.update(metric_cells(metrics))
        params = metrics.get("params")
        record["params_m"] = params
        train_log = eval_log = log
        if hybrid and not log:
            train_log = src.text(f"{base}/expert/experiment.log") or ""
            eval_log = src.text(f"{base}/hybrid_eval.log") or ""
            epochs, best_val, best_epoch = parse_epochs(train_log)
            for rel, text in (
                (f"{base}/expert/experiment.log", train_log),
                (f"{base}/hybrid_eval.log", eval_log),
            ):
                if text:
                    sources.append(src.label(rel))
        first = FIRST_DATE_RE.search(train_log)
        record["date"] = first.group(1) if first else None
        device = DEVICE_RE.search(train_log)
        record["gpu"] = device.group(1) if device else None
        n_eval = EVAL_N_RE.search(eval_log)
        record["n_test_slices"] = n_eval.group(1) if n_eval else None
        vram = VRAM_RE.search(train_log)
        if hybrid:
            record["epochs_logged"] = None
            record["expert_epochs_logged"] = epochs
            record["expert_best_val_miou"] = best_val
            record["expert_peak_train_vram_mb"] = vram.group(1) if vram else None
        else:
            record["best_val_miou"] = best_val
            record["best_val_epoch"] = best_epoch
            record["peak_train_vram_mb"] = vram.group(1) if vram else None
        record["source"] = "; ".join(sources)
        record["notes"] = " | ".join(notes)
        if not record["recipe_config"]:
            record["recipe_config"] = self.recipe_from_md(experiment, md_text)
        return record

    @staticmethod
    def recipe_from_md(experiment: str, md_text: str) -> str | None:
        """Return the first ``configs/*.yaml`` mentioned in the run's section."""
        section = md_section(md_text, experiment)
        hit = re.search(r"`(configs/[\w.-]+\.yaml)`", section or "")
        return hit.group(1) if hit else None


def standalone_record(
    loader: RunLoader, directory: str, parent: dict[str, object]
) -> dict[str, object] | None:
    """Build the record of ``eval_standalone.log`` re-evaluating ``directory``."""
    rel = f"experiments/{directory}/eval_standalone.log"
    log = loader.source.text(rel)
    if log is None:
        return None
    metrics = parse_log_metrics(log)
    record = dict(parent)
    record.update(metric_cells(metrics))
    record.update(
        {
            "experiment": f"{directory}-standalone",
            "kind": "standalone_eval",
            "status": "ok" if metrics else "FAILED",
            "params_m": None,
            "n_test_slices": (EVAL_N_RE.search(log) or [None, None])[1],
            "date": (FIRST_DATE_RE.search(log) or [None, None])[1],
            "gpu": None,
            "epochs_logged": None,
            "best_val_miou": None,
            "best_val_epoch": None,
            "peak_train_vram_mb": None,
            "source": "; ".join(
                [str(parent["config_file"] or ""), loader.source.label(rel)]
            ).strip("; "),
            "notes": (
                f"re-evaluation of best_model.pth of {directory} with the "
                "standalone evaluator (main-pipeline row keeps the Final line "
                "of experiment.log)"
            ),
        }
    )
    return record


def md_record(
    experiment: str,
    section_name: str,
    md_text: str,
    base_record: dict[str, object],
    override_yaml: str,
    original_run: str,
) -> dict[str, object]:
    """Build a record that exists only as prose in EXPERIMENTS.md."""
    section = md_section(md_text, section_name) or ""
    head = re.search(r"\((\d{4}-\d{2}-\d{2}), ([^)]+)\)", section)
    metrics = parse_md_metrics(section)
    record = dict(base_record)
    overrides = yaml.safe_load((ROOT / override_yaml).read_text(encoding="utf-8"))
    overrides.pop("base", None)
    cfg_cells = config_cells(overrides)
    record.update({k: v for k, v in cfg_cells.items() if v is not None})
    record.update(metric_cells(metrics))
    hit = re.search(r"`(configs/[\w.-]+\.yaml)`", section)
    record.update(
        {
            "experiment": experiment,
            "kind": "calibration",
            "status": "ok" if metrics else "FAILED",
            "date": head.group(1) if head else None,
            "gpu": head.group(2) if head else None,
            "original_run": original_run,
            "config_file": override_yaml,
            "recipe_config": hit.group(1) if hit else override_yaml,
            "params_m": None,
            "n_test_slices": "674" if "674 slices" in section else None,
            "hd95_policy": None,
            "epochs_logged": None,
            "expert_epochs_logged": None,
            "expert_best_val_miou": None,
            "expert_peak_train_vram_mb": None,
            "best_val_miou": None,
            "best_val_epoch": None,
            "peak_train_vram_mb": None,
            "source": f"docs/EXPERIMENTS.md#{section_name}; {override_yaml}",
            "notes": EXTRA_NOTES[CALIBRATION_ID],
        }
    )
    return record


def fusion_record(
    source: Source, original_run: str, notes: list[str]
) -> dict[str, object]:
    """Build the test34 record: shared expert settings plus the calibrated result."""
    base = f"experiments/{FUSION_ID}/test"
    config_file = f"{base}/config.yaml"
    metrics_file = f"{base}/{FUSION_MODE}/metrics.yaml"
    log_file = f"{base}/evaluate.log"
    expert_files = [f"{base}/{name}_expert_config.yaml" for name in ("irf", "srf", "ped")]
    fusion = config_cells(yaml.safe_load(source.text(config_file)))
    first, *others = (
        config_cells(yaml.safe_load(source.text(rel))) for rel in expert_files
    )
    record = {
        col: value
        for col, value in first.items()
        if all(other[col] == value for other in others)
    }
    record.update({col: fusion[col] for col in FUSION_CLEANUP_COLUMNS})
    record.update(metric_cells(yaml.safe_load(source.text(metrics_file))))
    record.update(
        {
            "experiment": FUSION_ID,
            "kind": "fusion",
            "status": "ok",
            "date": FIRST_DATE_RE.search(source.text(log_file)).group(1),
            "original_run": original_run,
            "config_file": config_file,
            "recipe_config": "configs/three_experts.yaml",
            "hybrid_mode": FUSION_MODE,
            "source": "; ".join([config_file, *expert_files, log_file, metrics_file]),
            "notes": " | ".join(notes),
        }
    )
    return record


def build_experiments() -> tuple[list[dict[str, object]], list[str]]:
    """Return all experiment records plus diagnostics for missing data."""
    md_text = EXPERIMENTS_MD.read_text(encoding="utf-8")
    index = parse_index(md_text)
    series = parse_series(EXPERIMENTS_DIR)
    current = RunLoader(Source(), series)
    history = RunLoader(Source(OLD_HISTORY_REV), series)
    records: list[dict[str, object]] = []
    warnings: list[str] = []
    by_name: dict[str, dict[str, object]] = {}

    for row in index:
        name = row["dir"]
        if name == CALIBRATION_ID:
            continue
        loader = current if (EXPERIMENTS_DIR / name).is_dir() else history
        notes: list[str] = []
        if name in RENUMBERED_FROM:
            old_id, host = RENUMBERED_FROM[name]
            notes.append(
                f"was {old_id} on the {host} before the 2026-12-15 chronological "
                "renumbering (docs/results/test_numbering.csv)"
            )
        extra = EXTRA_NOTES.get(name)
        if extra:
            notes.append(extra)
        if name == FUSION_ID:
            record = fusion_record(loader.source, row["original_run"], notes)
        else:
            record = loader.load(name, name, notes, row["original_run"], md_text)
        records.append(record)
        by_name[name] = record
        if loader is history:
            standalone = standalone_record(history, name, record)
            if standalone:
                records.append(standalone)
                by_name[standalone["experiment"]] = standalone

    for row in index:
        if row["dir"] == CALIBRATION_ID:
            records.append(
                md_record(
                    CALIBRATION_ID,
                    CALIBRATION_SECTION,
                    md_text,
                    by_name["test26"],
                    "configs/calibrated_hybrid.yaml",
                    row["original_run"],
                )
            )

    order = {row["dir"]: i for i, row in enumerate(index)}
    records.sort(
        key=lambda r: (
            order.get(str(r["experiment"]).split("-standalone")[0], 999),
            str(r["experiment"]).endswith("-standalone"),
        )
    )

    names = {str(r["experiment"]) for r in records}
    for row in index:
        if row["dir"] not in names:
            warnings.append(f"index row {row['dir']} has no record")
    for record in records:
        missing = [c for c in ("miou", "mdice") if record.get(c) is None]
        if record["status"] == "FAILED":
            warnings.append(f"{record['experiment']}: FAILED ({record['notes']})")
        elif missing:
            warnings.append(f"{record['experiment']}: missing {', '.join(missing)}")
        else:
            absent = [c for c in METRIC_COLUMNS if record.get(c) is None]
            if absent:
                warnings.append(
                    f"{record['experiment']}: empty cells {', '.join(absent)}"
                )
    return records, warnings


def build_benchmarks() -> list[dict[str, object]]:
    """Return one record per benchmark run and measured mode."""
    rows: list[dict[str, object]] = []
    for run_dir in sorted((EXPERIMENTS_DIR / "benchmarks").iterdir()):
        bench_path = run_dir / "benchmark.yaml"
        if not bench_path.is_file():
            continue
        bench = yaml.safe_load(bench_path.read_text(encoding="utf-8"))
        cfg_path = run_dir / "config.yaml"
        cfg = (
            yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            if cfg_path.is_file()
            else {}
        )
        log_path = run_dir / "benchmark.log"
        log = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
        checkpoint = re.search(r"Loading \w+ model from (\S+)", log)
        expert = re.search(r"expert weights (\S+?)\.\.\.", log)
        machine, role = classify_machine(bench.get("device"), bench.get("device_name"))
        for mode, stats in bench.get("modes", {}).items():
            warm = re.search(
                rf"Benchmarking mode '{mode}' with \d+ inputs \(warmup=(\d+)\)", log
            )
            rows.append(
                {
                    "benchmark_run": run_dir.name,
                    "date": run_dir.name[:10],
                    "machine": machine,
                    "role": role,
                    "device": bench.get("device"),
                    "device_name": bench.get("device_name"),
                    "torch_threads": bench.get("torch_threads"),
                    "arch": bench.get("arch"),
                    "model_name": cfg.get("MODEL_NAME"),
                    "params_m": bench.get("params_m"),
                    "mode": mode,
                    "mean_ms": stats.get("mean_ms"),
                    "median_ms": stats.get("median_ms"),
                    "p95_ms": stats.get("p95_ms"),
                    "n": stats.get("n"),
                    "warmup": warm.group(1) if warm else None,
                    "peak_vram_mb": stats.get("peak_vram_mb"),
                    "ms_per_bscan": stats.get("ms_per_bscan"),
                    "checkpoint": checkpoint.group(1) if checkpoint else None,
                    "expert_weights": expert.group(1) if expert else None,
                    "source": f"experiments/benchmarks/{run_dir.name}/benchmark.yaml",
                }
            )
    return rows


def write_csv(path: Path, columns: list[str], rows: list[dict[str, object]]) -> None:
    """Write rows to ``path`` with only the declared columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow([fmt(row.get(col)) for col in columns])


def main() -> int:
    """Regenerate both CSV files and print row counts and data gaps."""
    records, warnings = build_experiments()
    benchmarks = build_benchmarks()
    write_csv(ALL_CSV, ALL_COLUMNS, records)
    write_csv(BENCH_CSV, BENCH_COLUMNS, benchmarks)
    print(f"{ALL_CSV.relative_to(ROOT)}: {len(records)} rows")
    print(f"{BENCH_CSV.relative_to(ROOT)}: {len(benchmarks)} rows")
    for line in warnings:
        print(f"WARN {line}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
