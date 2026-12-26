import argparse
import logging
from pathlib import Path

from octseg.config import CONFIG_DIR, Config
from octseg.runs import add_resume_argument, archive_experiment_sources, start_run
from octseg.train import train_model

log = logging.getLogger(__name__)


def train_expert(run_dir, cfg: Config, epochs=None, resume=False):
    """
    Trains a binary expert for the fluid class `cfg.TARGET_CLASS` using the modular train_model logic.
    Best weights are written to ``<run_dir>/best_model.pth``; ``resume`` continues from ``<run_dir>/last_state.pth``.
    """
    if cfg.ARCH != "segformer":
        raise ValueError("train_expert requires ARCH=segformer")
    target_name = cfg.CLASS_NAMES[cfg.TARGET_CLASS]
    log.info(f"--- STARTING {target_name} EXPERT TRAINING ---")
    log.info(f"Target Class: {target_name}")
    log.info(f"Model: {cfg.MODEL_NAME} | Tversky Beta: {cfg.TVERSKY_BETA} | 2.5D: {cfg.USE_25D}")
    train_model(str(run_dir), cfg=cfg, epochs=epochs, resume=resume)
    log.info(f"Expert training finished. Best weights saved to {run_dir}/best_model.pth")


def main():
    parser = argparse.ArgumentParser(description="Train a binary fluid expert (IRF, SRF or PED)")
    parser.add_argument("--config", default=None, help="YAML config (default: configs/irf_expert.yaml)")
    parser.add_argument("--output", default=None, help="Run directory (default: outputs/runs/<timestamp>_<name>)")
    parser.add_argument("--name", default=None, help="Run name suffix (default: config file name)")
    parser.add_argument("--epochs", type=int, default=None, help="Override the number of epochs")
    add_resume_argument(parser)
    args = parser.parse_args()
    args.name = args.name or Path(args.config or "irf_expert").stem

    run_dir, cfg = start_run(args, parser, default_config=CONFIG_DIR / "irf_expert.yaml")
    log.info(f"Results directory: {run_dir}")
    train_expert(run_dir, cfg, epochs=args.epochs, resume=bool(args.resume))
    archive_experiment_sources(str(run_dir))


if __name__ == "__main__":
    main()
