"""Per-patient confusion matrices, Dice scores and paired patient-level bootstrap."""
import csv
from pathlib import Path

import numpy as np

FLUID_CLASSES = (1, 2, 3)


class PatientConfusion:
    """Accumulates one confusion matrix per patient (rows = ground truth, columns = prediction)."""

    def __init__(self, num_classes=4):
        self.num_classes = num_classes
        self.counts: dict[str, np.ndarray] = {}

    def update(self, patient: str, gt: np.ndarray, pred: np.ndarray) -> None:
        """Adds label masks of any matching shape; ground-truth labels outside the classes are ignored."""
        n = self.num_classes
        valid = (gt >= 0) & (gt < n)
        cm = np.bincount(
            n * gt[valid].astype(np.int64) + pred[valid].astype(np.int64), minlength=n ** 2
        ).reshape(n, n)
        self.counts[patient] = self.counts.get(patient, 0) + cm

    def save_csv(self, path) -> None:
        """Writes one row per patient with the columns ``gt<i>_pred<j>``."""
        n = self.num_classes
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["patient"] + [f"gt{i}_pred{j}" for i in range(n) for j in range(n)])
            for patient, cm in self.counts.items():
                writer.writerow([patient, *cm.ravel().tolist()])

    @classmethod
    def load_csv(cls, path) -> "PatientConfusion":
        """Reads a file written by `save_csv`."""
        with open(Path(path), newline="") as f:
            header, *rows = csv.reader(f)
        n = round((len(header) - 1) ** 0.5)
        result = cls(n)
        for patient, *values in rows:
            result.counts[patient] = np.array([int(v) for v in values], dtype=np.int64).reshape(n, n)
        return result


def fluid_dice(cm) -> float | None:
    """Dice pooled over the three fluids; None when neither ground truth nor prediction has fluid."""
    classes = list(FLUID_CLASSES)
    denominator = cm[classes].sum() + cm[:, classes].sum()
    if denominator == 0:
        return None
    return float(2 * np.diag(cm)[classes].sum() / denominator)


def class_dice(cm, c) -> float | None:
    """Dice of class `c`; None when it is absent from the ground truth."""
    gt = cm[c].sum()
    if gt == 0:
        return None
    return float(2 * cm[c, c] / (gt + cm[:, c].sum()))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], n_boot=10000, seed=42) -> dict:
    """Mean over patients of ``b - a`` with a 95% percentile interval from resampling patients.

    Raises:
        ValueError: if `a` and `b` do not cover the same patients.
    """
    if a.keys() != b.keys():
        raise ValueError(f"Patient sets differ: {sorted(a.keys() ^ b.keys())}")
    diffs = np.array([b[p] - a[p] for p in sorted(a)])
    n = len(diffs)
    samples = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    ci_low, ci_high = np.percentile(diffs[samples].mean(axis=1), [2.5, 97.5])
    return {"delta": float(diffs.mean()), "ci_low": float(ci_low), "ci_high": float(ci_high), "n": n}


def device_of(patient) -> str:
    """Scanner name: the prefix before the first underscore."""
    return patient.split("_", 1)[0]
