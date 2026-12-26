"""Crash-safe per-epoch training state (``last_state.pth``) and resume validation for `train_model`.

``best_model.pth`` stays a plain ``state_dict`` for the evaluators; ``last_state.pth`` additionally carries
optimizer, LR scheduler, GradScaler, epoch counter, best metric, metric history and RNG states.
"""
import os
import random
from pathlib import Path

import numpy as np
import torch

STATE_NAME = "last_state.pth"
_TMP_NAME = "last_state.tmp.pth"
FORMAT_VERSION = 1
_FINGERPRINT_KEYS = ("ARCH", "MODEL_NAME", "NUM_LABELS", "TARGET_CLASS", "USE_SAM", "USE_AMP", "VAL_INTERVAL",
                     "BATCH_SIZE", "ACCUMULATION_STEPS", "NEIGHBOR_OFFSET")


class ResumeError(RuntimeError):
    """The requested resume is impossible or unsafe; training must not start from scratch instead."""


def fingerprint(cfg, epochs):
    """Run-identity values that must match between the interrupted run and its resume."""
    values = {key: getattr(cfg, key) for key in _FINGERPRINT_KEYS}
    values["epochs"] = epochs
    return values


def capture_rng_state(generator):
    """Python, NumPy, torch (CPU + CUDA) and DataLoader-generator RNG states as torch-loadable values."""
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (kind, torch.from_numpy(keys.astype(np.int64)), pos, has_gauss, cached),
        "torch": torch.get_rng_state(),
        "generator": generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state, generator):
    """Inverse of `capture_rng_state`; the CUDA state is skipped when no CUDA device is present."""
    random.setstate(state["python"])
    kind, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((kind, keys.numpy().astype(np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(state["torch"])
    generator.set_state(state["generator"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_state(output_dir, cfg, epochs, completed_epochs, best_miou, history, model, optimizer, scheduler, scaler,
               generator):
    """Atomically writes ``<output_dir>/last_state.pth`` (temp file in the same directory, fsync, os.replace)."""
    state = {
        "version": FORMAT_VERSION,
        "fingerprint": fingerprint(cfg, epochs),
        "epoch": completed_epochs,
        "best_miou": float(best_miou),
        "history": {name: [float(v) for v in values] for name, values in history.items()},
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "rng": capture_rng_state(generator),
    }
    final = Path(output_dir) / STATE_NAME
    tmp = Path(output_dir) / _TMP_NAME
    try:
        with open(tmp, "wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, final)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_state(output_dir, cfg, epochs):
    """Reads and validates ``<output_dir>/last_state.pth`` for a resume.

    States written before NEIGHBOR_OFFSET existed count as offset 1, the only behaviour at that time.

    Raises:
        ResumeError: file missing/unreadable, produced by another format or configuration, or the run is finished.
    """
    path = Path(output_dir) / STATE_NAME
    if not path.is_file():
        raise ResumeError(f"Cannot resume: {path} not found. Refusing to train from scratch.")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        raise ResumeError(f"Cannot resume: {path} is unreadable ({e}).") from e
    if state.get("version") != FORMAT_VERSION:
        raise ResumeError(f"Cannot resume: {path} has format version {state.get('version')}, expected {FORMAT_VERSION}.")
    expected = fingerprint(cfg, epochs)
    saved = {"NEIGHBOR_OFFSET": 1, **state["fingerprint"]}
    diff = {k: (saved.get(k), v) for k, v in expected.items() if saved.get(k) != v}
    if diff:
        raise ResumeError(f"Cannot resume: configuration differs from the interrupted run (saved, now): {diff}.")
    if state["epoch"] >= epochs:
        raise ResumeError(f"Run in {output_dir} already finished ({state['epoch']}/{epochs} epochs); nothing to resume.")
    return state


def apply_state(state, model, optimizer, scheduler, scaler, generator):
    """Loads a validated `load_state` result into the live objects. Returns (start_epoch, best_miou, history)."""
    try:
        model.load_state_dict(state["model"])
    except RuntimeError as e:
        raise ResumeError(f"Cannot resume: model weights in {STATE_NAME} do not match the model ({e}).") from e
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    restore_rng_state(state["rng"], generator)
    return state["epoch"], state["best_miou"], state["history"]
