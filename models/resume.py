"""Epoch-boundary training restoration and reproducible random state."""

import copy
import csv
import random
import warnings
from pathlib import Path

import numpy as np
import torch

from models.artifacts import write_checkpoint
from models.feature_engineering import FEATURE_CALLBACKS
from models.model_factory import build_model


def load_resume_checkpoint(path):
    """Load a complete epoch; legacy best checkpoints remain usable."""
    path = Path(path).resolve()
    if path.is_dir():
        path = path / ("last.pt" if (path / "last.pt").exists() else "best.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    best_path = path.with_name("best.pt")
    if path.name == "last.pt" and best_path.exists():
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        if best["epoch"] > checkpoint["epoch"] and "training_state" in best:
            # A stop between writing best.pt and last.pt still completed this epoch.
            checkpoint = best
    if checkpoint.get("metrics", {}).get("incomplete"):
        raise ValueError("Cannot resume a partial epoch; use the run's last.pt or best.pt")
    if checkpoint.get("optimizer_state_dict") is None:
        raise ValueError("Checkpoint has no optimizer state; it cannot resume training")
    if not checkpoint["config"]["no_lr_scheduler"] and checkpoint.get("scheduler_state_dict") is None:
        raise ValueError("Checkpoint has no cosine scheduler state")
    return path, checkpoint


def resume_arguments(parser, argv, initial):
    """Use saved training settings, allowing only explicit resume overrides."""
    path, checkpoint = load_resume_checkpoint(initial.resume)
    config = checkpoint["config"]
    destinations = {action.dest for action in parser._actions}
    defaults = {key: value for key, value in config.items() if key in destinations}
    if defaults.get("feature_engineering") == "combined":
        defaults["feature_engineering"] = [c["name"] for c in config["feature_parameters"]["components"]]
    defaults.update(
        resume=path, additional_epochs=None,
        output=path.parent if path.name == "last.pt" else path.parent.with_name(path.parent.name + "_resumed"),
    )
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    mutable = {"resume", "output", "additional_epochs", "device", "threads", "no_progress", "time_limit_seconds"}
    if args.additional_epochs is not None:
        mutable.update(("learning_rate", "min_lr", "patience"))
    for key, value in defaults.items():
        if key not in mutable and str(getattr(args, key)) != str(value):
            raise ValueError(f"Cannot change --{key.replace('_', '-')} when resuming")
    args.resume = path
    if args.additional_epochs is not None:
        args.epochs = checkpoint["epoch"] + args.additional_epochs
    return args


def capture_random_state(rng):
    """Use only weights_only-compatible values in saved RNG state."""
    name, keys, position, gaussian, cached = np.random.get_state()
    return dict(
        python=random.getstate(), numpy=(name, keys.tolist(), position, gaussian, cached),
        shuffle=copy.deepcopy(rng.bit_generator.state), torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_random_state(state, rng):
    """Restore randomness after model and optimizer construction."""
    random.setstate(state["python"])
    name, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    rng.bit_generator.state = state["shuffle"]
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Exact CUDA RNG restoration requires the original GPU count")
        torch.cuda.set_rng_state_all(state["cuda"])


def legacy_training_state(path, checkpoint, args):
    """Recover available history up to an older best checkpoint's epoch."""
    warnings.warn("Legacy checkpoint: RNG state was not saved; continuation is not bit-for-bit reproducible.")
    history_path = path.parent / "history.csv"
    history = []
    if history_path.exists():
        with history_path.open(newline="", encoding="utf-8") as stream:
            history = [
                {key: int(value) if key == "epoch" else float(value) for key, value in row.items()}
                for row in csv.DictReader(stream) if int(row["epoch"]) <= checkpoint["epoch"]
            ]
    if not history or history[-1]["epoch"] != checkpoint["epoch"]:
        history.append(checkpoint["metrics"])
    best, stale, best_epoch = None, 0, None
    for row in history:
        value = row["valid_wp"] if args.monitor == "wp" else -row["valid_mse"]
        if best is None or value > best + args.min_delta:
            best, stale, best_epoch = value, 0, row["epoch"]
        else:
            stale += 1
    return dict(history=history, best=best, stale=stale, best_epoch=best_epoch)


def restored_model(args, checkpoint):
    """Restore saved feature definitions and normalization buffers."""
    config = checkpoint["config"]
    name = config["feature_engineering"]
    callback = None
    if name != "none":
        callback = FEATURE_CALLBACKS[name](**config.get("feature_parameters", {}))
    construction = copy.copy(args)
    construction.normalize = False
    model, metadata = build_model(construction, compute_features=callback)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model, metadata


def validate_resume_output(args, checkpoint, state):
    """Protect later history and ensure a branch can retain its best model."""
    output, source = args.output.resolve(), args.resume.parent
    in_place = output == source and args.resume.name == "last.pt"
    if output.exists() and any(output.iterdir()) and not in_place:
        raise FileExistsError("Resume output must be empty unless resuming last.pt in its own directory")
    if state["stale"] >= args.patience and args.additional_epochs is None:
        raise ValueError("Run already early-stopped; use --additional-epochs to continue")
    if checkpoint["epoch"] >= args.epochs:
        raise ValueError("Run already reached its epoch limit; use --additional-epochs")
    history_path = output / "history.csv"
    if in_place and history_path.exists():
        try:
            with history_path.open(newline="", encoding="utf-8") as stream:
                epochs = [int(row["epoch"]) for row in csv.DictReader(stream)]
        except (KeyError, TypeError, ValueError, csv.Error):
            warnings.warn("Incomplete history.csv; restoring history from the checkpoint.")
            epochs = []
        if any(epoch > checkpoint["epoch"] for epoch in epochs):
            raise ValueError("Output has later history than this checkpoint; choose a new --output")
    best = None
    if state["best_epoch"] is not None:
        best_path = args.resume if args.resume.name == "best.pt" else source / "best.pt"
        best = torch.load(best_path, map_location="cpu", weights_only=True)
        if best["epoch"] != state["best_epoch"]:
            raise ValueError("Saved best checkpoint does not match resume history")
    return best


def prepare_resume_output(args, best):
    """Copy the best checkpoint when branching into a fresh run directory."""
    if best is not None and args.output.resolve() != args.resume.parent:
        write_checkpoint(args.output / "best.pt", best)
