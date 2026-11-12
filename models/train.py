"""Compatibility entry point for training; reusable code lives in dedicated modules."""

from models.cli.train import main, parse_args
from models.engine import run_epoch
from models.training import configure_device, fit, resume_fit, train_epochs

__all__ = [
    "configure_device",
    "fit",
    "main",
    "parse_args",
    "resume_fit",
    "run_epoch",
    "train_epochs",
]

if __name__ == "__main__":
    main()
