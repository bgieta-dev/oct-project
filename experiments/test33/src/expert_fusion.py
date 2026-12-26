"""Calibration and fusion of three binary fluid experts (IRF, SRF, PED).

An expert's confidence is p = softmax probability of class 1. For a 2-class model logit(p) equals the difference of
its two logits, so experts are passed around as [3, H, W] logit maps, which do not saturate at p = 1.
"""
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from octseg.postprocess import clean_regions, volumetric_consistency_filter
from octseg.splits import load_splits

FLUID_CLASSES = (1, 2, 3)
MODES = ("calibrated", "raw", "base_average")
THRESHOLD = 0.5
BASE_WEIGHT = 0.5
ECE_BINS = 15
MIN_SLOPE = 1e-6


@dataclass(frozen=True)
class PlattScaling:
    """Calibrated confidence q = sigmoid(a * logit(p) + b)."""

    a: float
    b: float

    def __call__(self, logits):
        return expit(self.a * logits + self.b)


IDENTITY = PlattScaling(1.0, 0.0)


class LogitHistogram:
    """Label-split histogram of logit(p); memory does not grow with the number of pixels.

    Bins are 0.01 wide on [-50, 50]; logits outside that range are counted in the outermost bins.
    """

    LIMIT = 50.0
    WIDTH = 0.01
    BINS = round(2 * LIMIT / WIDTH)

    def __init__(self):
        self.counts = np.zeros((2, self.BINS), dtype=np.int64)
        self.centres = (np.arange(self.BINS) + 0.5) * self.WIDTH - self.LIMIT

    def update(self, logits, positive):
        """Adds pixels: `logits` and the boolean mask `positive` have the same shape."""
        bins = np.clip((logits + self.LIMIT) / self.WIDTH, 0, self.BINS - 1).astype(np.int64)
        self.counts += np.bincount((bins + self.BINS * positive).ravel(), minlength=2 * self.BINS).reshape(2, -1)

    def nll(self, scaling):
        """Mean negative log-likelihood per pixel."""
        z = scaling.a * self.centres + scaling.b
        negative, positive = self.counts
        return float((negative @ np.logaddexp(0, z) + positive @ np.logaddexp(0, -z)) / self.counts.sum())

    def ece(self, scaling):
        """Expected calibration error of the fluid probability over 15 equal-width bins."""
        q = scaling(self.centres)
        bins = np.minimum((q * ECE_BINS).astype(np.int64), ECE_BINS - 1)
        predicted = np.bincount(bins, weights=q * self.counts.sum(axis=0), minlength=ECE_BINS)
        observed = np.bincount(bins, weights=self.counts[1], minlength=ECE_BINS)
        return float(np.abs(predicted - observed).sum() / self.counts.sum())

    def platt_scaling(self):
        """Minimises the negative log-likelihood over (a, b) with a > 0.

        Raises ValueError if a label is absent and RuntimeError if the optimiser does not converge.
        """
        if not self.counts.any(axis=1).all():
            raise ValueError("Calibration needs both fluid and background pixels")
        total = self.counts.sum(axis=0)
        n = total.sum()

        def gradient(params):
            residual = total * PlattScaling(*params)(self.centres) - self.counts[1]
            return np.array([residual @ self.centres, residual.sum()]) / n

        result = minimize(
            lambda params: self.nll(PlattScaling(*params)), x0=(1.0, 0.0), jac=gradient, method="L-BFGS-B",
            bounds=[(MIN_SLOPE, None), (None, None)], options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1000},
        )
        if not result.success:
            raise RuntimeError(f"Platt scaling did not converge: {result.message}")
        return PlattScaling(*map(float, result.x))


def calibrate_experts(slices, split_dir):
    """Fits one Platt scaling per expert on the frozen validation patients.

    Args:
        slices: iterable of (patient, expert logits [3, H, W], ground-truth labels [H, W]).
        split_dir: directory of the frozen split lists.

    Returns:
        Dict class -> {a, b, nll_before, nll_after, ece_before, ece_after, n_pixels, n_positive}.

    Raises ValueError for a patient outside the validation split or if a validation patient is missing.
    """
    _, val, test = load_splits(split_dir)
    allowed = set(val) - set(test)
    histograms = {c: LogitHistogram() for c in FLUID_CLASSES}
    seen = set()
    for patient, logits, gt in slices:
        if patient not in allowed:
            raise ValueError(f"Calibration is restricted to validation patients, got {patient}")
        seen.add(patient)
        for c, histogram in histograms.items():
            histogram.update(logits[c - 1], gt == c)
    if seen != set(val):
        raise ValueError(f"Calibration needs all validation patients, missing {sorted(set(val) - seen)}")

    report = {}
    for c, histogram in histograms.items():
        scaling = histogram.platt_scaling()
        report[c] = {
            **asdict(scaling),
            "nll_before": histogram.nll(IDENTITY), "nll_after": histogram.nll(scaling),
            "ece_before": histogram.ece(IDENTITY), "ece_after": histogram.ece(scaling),
            "n_pixels": int(histogram.counts.sum()), "n_positive": int(histogram.counts[1].sum()),
        }
    return report


def fusion_scores(mode, logits, scalings, base_probs=None):
    """Per-fluid scores [3, H, W] compared by `fuse`.

    Args:
        mode: "calibrated" (q), "raw" (p) or "base_average" (mean of the base softmax and q).
        logits: expert logit maps [3, H, W] in class order.
        scalings: dict class -> PlattScaling.
        base_probs: base softmax [4, H, W]; only read by "base_average".
    """
    if mode == "raw":
        return expit(logits)
    q = np.stack([scalings[c](logits[c - 1]) for c in FLUID_CLASSES])
    if mode == "calibrated":
        return q
    if mode == "base_average":
        return BASE_WEIGHT * base_probs[1:] + (1 - BASE_WEIGHT) * q
    raise ValueError(f"Unknown fusion mode {mode!r}; expected one of {MODES}")


def fuse(scores):
    """Label mask: background where every score is below 0.5, else the highest score (ties: lowest class id)."""
    return np.where(scores.max(axis=0) >= THRESHOLD, scores.argmax(axis=0) + 1, 0).astype(np.uint8)


class OverlapStats:
    """Counts pixels where two or more fluids reach the 0.5 cutoff, before any clean-up."""

    def __init__(self):
        self.fluid = 0
        self.wins = np.zeros(len(FLUID_CLASSES) + 1, dtype=np.int64)

    def update(self, scores, mask):
        """Adds one slice: `scores` [3, H, W] and the fused `mask` [H, W]."""
        claims = (scores >= THRESHOLD).sum(axis=0)
        self.fluid += int(np.count_nonzero(claims))
        self.wins += np.bincount(mask[claims >= 2], minlength=len(self.wins))

    def compute(self):
        contested = int(self.wins.sum())
        return {
            "fluid_pixels": self.fluid,
            "contested_pixels": contested,
            "contested_share": contested / self.fluid if self.fluid else 0.0,
            "contested_wins": {c: int(self.wins[c]) for c in FLUID_CLASSES},
        }


def clean_volume(masks, cfg):
    """Clean-up of calibrated test26 on one patient's masks [Z, H, W].

    Per slice: 3x3 opening of IRF, then removal of regions below HYBRID_IRF_MIN_REGION_SIZE (IRF) or
    MIN_REGION_SIZE (SRF, PED). Then, with USE_VOLUMETRIC_FILTER, removal of 3D components spanning fewer than
    VOLUMETRIC_MIN_SLICES slices.
    """
    min_sizes = {1: cfg.HYBRID_IRF_MIN_REGION_SIZE, 2: cfg.MIN_REGION_SIZE, 3: cfg.MIN_REGION_SIZE}
    volume = np.stack([clean_regions(mask, min_sizes, irf_open=True) for mask in masks])
    if cfg.USE_VOLUMETRIC_FILTER:
        volume = volumetric_consistency_filter(volume, min_slices=cfg.VOLUMETRIC_MIN_SLICES)
    return volume
