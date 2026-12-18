import argparse
import logging

from octseg.config import CONFIG_DIR, Config
from octseg.runs import add_resume_argument, archive_experiment_sources, start_run
from octseg.train import train_model

log = logging.getLogger(__name__)


def train_expert(run_dir, cfg: Config, epochs=None, resume=False):
    """
    Trains the Binary IRF Expert using the modular train_model logic.
    Target: mit-b0 architecture with high-recall Tversky loss.
    Best weights are written to ``<run_dir>/best_model.pth``; ``resume`` continues from ``<run_dir>/last_state.pth``.
    """
    if cfg.ARCH != "segformer":
        raise ValueError("train_expert requires ARCH=segformer")
    log.info("--- STARTING IRF EXPERT TRAINING ---")
    log.info(f"Target Class: {cfg.CLASS_NAMES[cfg.TARGET_CLASS]}")
    log.info(f"Model: {cfg.MODEL_NAME} | Tversky Beta: {cfg.TVERSKY_BETA} | 2.5D: {cfg.USE_25D}")
    train_model(str(run_dir), cfg=cfg, epochs=epochs, resume=resume)
    log.info(f"Expert training finished. Best weights saved to {run_dir}/best_model.pth")


def main():
    parser = argparse.ArgumentParser(description="Train the binary IRF expert")
    parser.add_argument("--config", default=None, help="YAML config (default: configs/irf_expert.yaml)")
    parser.add_argument("--output", default=None, help="Run directory (default: outputs/runs/<timestamp>_<name>)")
    parser.add_argument("--name", default="irf_expert", help="Run name suffix (default: irf_expert)")
    parser.add_argument("--epochs", type=int, default=None, help="Override the number of epochs")
    add_resume_argument(parser)
    args = parser.parse_args()

    run_dir, cfg = start_run(args, parser, default_config=CONFIG_DIR / "irf_expert.yaml")
    log.info(f"Results directory: {run_dir}")
    train_expert(run_dir, cfg, epochs=args.epochs, resume=bool(args.resume))
    archive_experiment_sources(str(run_dir))


if __name__ == "__main__":
    main()
