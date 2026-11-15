"""Reusable training orchestration, optimization, and checkpoint lifecycle."""

from __future__ import annotations

import random
import time
from functools import partial

import numpy as np
import pyarrow.parquet as pq
import torch

from models.artifacts import save_checkpoint, write_checkpoint, write_config
from models.data import resolve_groups
from models.engine import TrainingTimeLimitReached, run_epoch
from models.history import epoch_metrics, report_epoch, write_history
from models.loss import LOSS_FUNCTIONS, cosine_loss_alpha
from models.model_factory import build_model
from models.resume import (
    capture_random_state, legacy_training_state, load_resume_checkpoint,
    prepare_resume_output, restore_random_state, restored_model,
    validate_resume_output,
)


def validate_run(args, train_groups, valid_groups):
    """Reject conflicting datasets, sequence selections, and output paths."""
    same_source = args.train.samefile(args.validation)
    if same_source and (train_groups is None or valid_groups is None):
        raise ValueError(
            "One dataset requires explicit disjoint training/validation groups"
        )
    if train_groups is not None and args.normalize:
        raise ValueError("Normalization over explicit training groups is not supported")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new --output")
    if args.normalize:
        if args.normalization_cache is None:
            args.normalization_cache = args.train.with_suffix(".normalization.json")
        if args.normalization_cache.resolve() in (
            args.train.resolve(),
            args.validation.resolve(),
        ):
            raise ValueError(
                "Normalization cache must differ from training and validation files"
            )
    return same_source


def configure_device(threads, device_name):
    """Configure execution threads and select a device without changing seeds."""
    torch.set_num_threads(threads)
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    return device


def configure_runtime(seed, threads, device_name):
    """Seed training randomness and resolve the execution device."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = configure_device(threads, device_name)
    return device, np.random.default_rng(seed)


def create_optimizer(model, args):
    """Construct AdamW and the optional epoch-based cosine schedule."""
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    return optimizer, create_scheduler(optimizer, args, args.epochs)


def create_scheduler(optimizer, args, epochs):
    """Construct a cosine phase of the requested length, or constant LR."""
    return (
        None
        if args.no_lr_scheduler
        else torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
            eta_min=args.min_lr,
        )
    )


def restore_optimization(optimizer, scheduler, args, checkpoint, state, rng):
    """Continue the existing schedule or explicitly start an extra-epoch phase."""
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if args.additional_epochs is not None:
        for group in optimizer.param_groups:
            group["lr"] = group["initial_lr"] = args.learning_rate
        scheduler = create_scheduler(optimizer, args, args.additional_epochs)
        state["stale"] = 0
    if "random_state" in state:
        restore_random_state(state["random_state"], rng)
    return scheduler


def snapshot_weights(model):
    """Keep an independent CPU snapshot without retaining computation graphs."""
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def save_averaged_best(model, args, config, state, *, improved):
    """Track adjacent complete epochs and publish the current best's average."""
    averaging = state["weight_averaging"]
    metrics = state["history"][-1] if state["history"] else {"epoch": 0}
    if metrics["epoch"] <= averaging["epoch"]:
        return
    current = snapshot_weights(model)
    pending = averaging.get("pending")
    if improved:
        pending = dict(left=averaging["previous"], center=current, metrics=metrics)
    if pending is not None:
        center = pending["center"]
        left = center if pending["left"] is None else pending["left"]
        right = center if improved else current
        weights = {
            name: left[name] * 0.2 + value * 0.6 + right[name] * 0.2
            if value.is_floating_point() or value.is_complex() else value.clone()
            for name, value in center.items()
        }
        write_checkpoint(args.output / "best.pt", dict(
            model_state_dict=weights, config=config, epoch=pending["metrics"]["epoch"],
            metrics=pending["metrics"], optimizer_state_dict=None, scheduler_state_dict=None,
            weight_averaging=dict(
                coefficients=[0.2, 0.6, 0.2],
                left_epoch=None if pending["left"] is None else pending["metrics"]["epoch"] - 1,
                center_epoch=pending["metrics"]["epoch"],
                right_epoch=None if improved else metrics["epoch"],
                metrics_source="unaveraged_center_epoch",
            ),
        ))
    averaging.update(previous=current, epoch=metrics["epoch"],
                     pending=pending if improved else None)


def save_training_checkpoint(model, optimizer, scheduler, args, config, state, rng, *, best=False):
    """Save the latest complete epoch, including selection and random state."""
    metrics = state["history"][-1] if state["history"] else {"epoch": 0}
    averaging = getattr(args, "weight_averaging", False)
    if averaging:
        save_averaged_best(model, args, config, state, improved=best)
    training_state = {**state, "random_state": capture_random_state(rng)}
    if best and not averaging:
        save_checkpoint(args.output, model, config, metrics, optimizer=optimizer,
                        scheduler=scheduler, training_state=training_state)
    save_checkpoint(args.output, model, config, metrics, optimizer=optimizer,
                    scheduler=scheduler, filename="last.pt", training_state=training_state)


def prepare_loss_schedule(args, state, start_epoch):
    """Persist cosine phase boundaries so ordinary resumes preserve the schedule."""
    if args.loss != "weighted_clipped_mse":
        return None
    schedule = state.get("loss_alpha_schedule")
    if (schedule is None or getattr(args, "additional_epochs", None) is not None
            or schedule["initial"] != getattr(args, "loss_alpha", 1.0)):
        state["loss_alpha_schedule"] = dict(
            initial=getattr(args, "loss_alpha", 1.0),
            final=getattr(args, "loss_alpha_final", None),
            start_epoch=start_epoch,
            epochs=args.epochs - start_epoch + 1,
        )
    for row in state["history"]:
        row.setdefault("loss_alpha", 1.0)
    return state["loss_alpha_schedule"]


def train_epochs(
    model, train, valid, train_groups, valid_groups, *, args, config, device, rng,
    checkpoint=None, state=None,
):
    """Run optimization, validation, checkpoint selection, and early stopping."""
    optimizer, scheduler = create_optimizer(model, args)
    time_limit = getattr(args, "time_limit_seconds", None)
    deadline = None if time_limit is None else time.monotonic() + time_limit
    if state is None:
        state = dict(best=None, stale=0, history=[], best_epoch=None)
    if checkpoint is not None:
        scheduler = restore_optimization(optimizer, scheduler, args, checkpoint, state, rng)
    history = state["history"]
    start_epoch = 1 if checkpoint is None else checkpoint["epoch"] + 1
    if getattr(args, "weight_averaging", False):
        state.setdefault("weight_averaging", dict(
            epoch=start_epoch - 1,
            previous=None if checkpoint is None else snapshot_weights(model),
            pending=None,
        ))
    loss_schedule = prepare_loss_schedule(args, state, start_epoch)
    save_training_checkpoint(model, optimizer, scheduler, args, config, state, rng)
    settings = dict(
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        device=device,
        progress=not args.no_progress,
        deadline=deadline,
        loader_workers=getattr(args, "loader_workers", 1),
    )
    validation_has_scoring_mask = "is_scored" in valid.schema_arrow.names
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        learning_rate = optimizer.param_groups[0]["lr"]
        loss_fn = LOSS_FUNCTIONS[args.loss]
        if loss_schedule is not None:
            alpha = cosine_loss_alpha(epoch=epoch, **loss_schedule)
            loss_fn = partial(loss_fn, alpha=alpha)
            print(f"Loss alpha: {alpha:.6g}", flush=True)
        try:
            training = run_epoch(
                model,
                train,
                rng.permutation(train_groups).tolist(),
                optimizer=optimizer,
                loss_fn=loss_fn,
                data_path=args.train,
                **settings,
            )
            validation = run_epoch(
                model,
                valid,
                valid_groups,
                validation=validation_has_scoring_mask,
                data_path=args.validation,
                **settings,
            )
        except TrainingTimeLimitReached:
            output = args.output / "time_limit"
            output.mkdir(parents=True, exist_ok=True)
            save_checkpoint(
                output,
                model,
                config,
                {
                    "epoch": epoch,
                    "incomplete": True,
                    "stop_reason": "time_limit",
                },
                optimizer=optimizer,
                scheduler=scheduler,
            )
            print(
                f"Wall-clock limit reached; current weights saved to {output / 'best.pt'}. "
                "Resume from last.pt to repeat the interrupted epoch.",
                flush=True,
            )
            break
        except KeyboardInterrupt:
            print("Training interrupted; resume from last.pt to repeat this epoch.", flush=True)
            break
        if scheduler is not None:
            scheduler.step()
        row = epoch_metrics(
            epoch,
            training,
            validation,
            learning_rate,
            optimizer.param_groups[0]["lr"],
        )
        if loss_schedule is not None:
            row["loss_alpha"] = alpha
        history.append(row)
        # Negate MSE so both monitors use the same higher-is-better rule.
        value = row["valid_wp"] if args.monitor == "wp" else -row["valid_mse"]
        improved = state["best"] is None or value > state["best"] + args.min_delta
        if improved:
            state.update(best=value, stale=0, best_epoch=epoch)
        else:
            state["stale"] += 1
        save_training_checkpoint(model, optimizer, scheduler, args, config, state, rng, best=improved)
        write_history(args.output, history)
        report_epoch(
            row,
            args.loss,
            state["stale"],
            args.patience,
            deadline - time.monotonic() if deadline else None,
        )
        if state["stale"] >= args.patience:
            print(f"Early stopping on validation {args.monitor}.")
            break
    return history


def fit(args, *, train_groups=None, valid_groups=None):
    """Fit with sampled sequences or explicit disjoint sequence selections."""
    if getattr(args, "resume", None) is not None:
        if train_groups is not None or valid_groups is not None:
            raise ValueError("Resume uses the checkpoint's saved sequence selections")
        return resume_fit(args)
    same_source = validate_run(args, train_groups, valid_groups)
    device, rng = configure_runtime(args.seed, args.threads, args.device)
    with pq.ParquetFile(args.train) as train, pq.ParquetFile(args.validation) as valid:
        train_groups = resolve_groups(train, args.train_sequences, rng, train_groups)
        valid_groups = resolve_groups(valid, args.valid_sequences, rng, valid_groups)
        if same_source and set(train_groups).intersection(valid_groups):
            raise ValueError("Training and validation groups must be disjoint")
        model, metadata = build_model(args, train_groups=train_groups)
        model.to(device)
        config = write_config(args, device, train_groups, valid_groups, metadata)
        print(
            f"Device: {device}; train: {len(train_groups)} sequences; "
            f"validation: {len(valid_groups)}",
        )
        return train_epochs(
            model,
            train,
            valid,
            train_groups,
            valid_groups,
            args=args,
            config=config,
            device=device,
            rng=rng,
        )


def resume_fit(args):
    """Restore a run without resampling data or recomputing normalization."""
    args.resume, checkpoint = load_resume_checkpoint(args.resume)
    state = checkpoint.get("training_state")
    if state is None:
        state = legacy_training_state(args.resume, checkpoint, args)
    best = validate_resume_output(args, checkpoint, state)
    device, rng = configure_runtime(args.seed, args.threads, args.device)
    with pq.ParquetFile(args.train) as train, pq.ParquetFile(args.validation) as valid:
        train_groups = resolve_groups(train, None, rng, checkpoint["config"]["train_groups"])
        valid_groups = resolve_groups(valid, None, rng, checkpoint["config"]["valid_groups"])
        if args.train.samefile(args.validation) and set(train_groups).intersection(valid_groups):
            raise ValueError("Training and validation groups must be disjoint")
        model, metadata = restored_model(args, checkpoint)
        model.to(device)
        config = write_config(args, device, train_groups, valid_groups, metadata)
        prepare_resume_output(args, best)
        if state["history"]:
            write_history(args.output, state["history"])
        print(f"Resuming epoch {checkpoint['epoch'] + 1}/{args.epochs} from {args.resume}", flush=True)
        return train_epochs(
            model, train, valid, train_groups, valid_groups,
            args=args, config=config, device=device, rng=rng, checkpoint=checkpoint, state=state,
        )
