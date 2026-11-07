"""Run configuration and model checkpoint persistence."""

import json
from pathlib import Path

import torch

from utils import FEATURE_COLUMNS, TARGET_COLUMNS


def write_config(args, device, train_groups, valid_groups, model_metadata):
    """Record resolved settings and sequence selections for a new run."""
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        optimizer="AdamW",
        lr_scheduler="constant" if args.no_lr_scheduler else "cosine",
        device=str(device),
        train_groups=train_groups,
        valid_groups=valid_groups,
        features=FEATURE_COLUMNS,
        targets=list(TARGET_COLUMNS),
        **model_metadata,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8",
    )
    return config


def save_checkpoint(output, model, config, metrics):
    """Save the existing inference-checkpoint format for the best epoch."""
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": config,
            "epoch": metrics["epoch"],
            "metrics": metrics,
        },
        output / "best.pt",
    )
