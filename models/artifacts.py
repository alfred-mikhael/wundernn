"""Run configuration and model checkpoint persistence."""

import json
from pathlib import Path

import torch

from utils import FEATURE_COLUMNS, TARGET_COLUMNS

from models.config import CONFIG_SCHEMA_VERSION


def write_config(args, device, train_groups, valid_groups, model_metadata):
    """Record resolved settings and sequence selections for a new run."""
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        config_schema_version=CONFIG_SCHEMA_VERSION,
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


def save_checkpoint(
    output, model, config, metrics, *, optimizer=None, scheduler=None,
    filename="best.pt", training_state=None,
):
    """Save model and matching optimization state in one checkpoint."""
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
        "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        "config": config,
        "epoch": metrics["epoch"],
        "metrics": metrics,
    }
    if training_state is not None:
        checkpoint["training_state"] = training_state
    write_checkpoint(output / filename, checkpoint)


def write_checkpoint(path, checkpoint):
    """Replace a checkpoint only after its temporary file is fully written."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(checkpoint, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
