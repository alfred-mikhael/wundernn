"""Train a causal sequence model with AdamW and cosine learning-rate decay.

Run from the starterpack root: python -m models.train --help
Cosine annealing runs over --epochs; --patience controls early stopping only.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from explore_features import positive_int
from models.artifacts import save_checkpoint, write_config
from models.data import prefetch_batches, resolve_groups
from models.feature_engineering import FEATURE_CALLBACKS
from models.history import epoch_metrics, report_epoch, write_history
from models.loss import LOSS_FUNCTIONS, raw_mse
from models.model_factory import MODELS, build_model, validate_model_options
from models.resume import (
    capture_random_state, legacy_training_state, load_resume_checkpoint,
    prepare_resume_output, restore_random_state, restored_model,
    resume_arguments, validate_resume_output,
)
from utils import SEQUENCE_LENGTH, TARGET_COLUMNS, GlobalAccumulator


class TrainingTimeLimitReached(Exception):
    """Stop at a chunk boundary without reporting an incomplete epoch."""


def check_deadline(deadline):
    """Use monotonic wall time so clock corrections cannot affect the budget."""
    if deadline is not None and time.monotonic() >= deadline:
        raise TrainingTimeLimitReached
    return time.monotonic()


def run_chunk(model, features, targets, mask, hidden, *, device, optimizer, loss_fn):
    """Advance state on every row and optimize only the selected predictions."""
    inputs = torch.from_numpy(features).to(device)
    labels = torch.from_numpy(targets).to(device)
    # Select on CPU to avoid synchronizing CUDA for a dynamic boolean index.
    indices = np.flatnonzero(mask.reshape(-1))
    selected = torch.from_numpy(indices).to(device)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    output, hidden = model(inputs, hidden)
    if not torch.isfinite(output).all():
        raise FloatingPointError("Model produced nonfinite predictions")
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    if indices.size:
        selected_output = output.reshape(-1, len(TARGET_COLUMNS)).index_select(
            0, selected
        )
        selected_labels = labels.reshape(-1, len(TARGET_COLUMNS)).index_select(
            0, selected
        )
        loss = loss_fn(selected_output, selected_labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite loss")
        errors = (selected_output.detach() - selected_labels).square()
        totals[0] = errors.double().sum()
        totals[1] = loss.detach().double() * errors.numel()
        if optimizer is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
    if optimizer is not None and hidden is not None:
        hidden = hidden.detach()
    return output.detach(), hidden, totals, indices.size * len(TARGET_COLUMNS)


def run_batch(
    model,
    features,
    targets,
    masks,
    *,
    chunk_size,
    device,
    optimizer,
    loss_fn,
    progress,
    deadline=None,
):
    """Process complete independent sequences with truncated backpropagation."""
    hidden, elements = None, 0
    predictions = np.empty_like(targets) if optimizer is None else None
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    for start in range(0, features.shape[1], chunk_size):
        check_deadline(deadline)
        end = min(start + chunk_size, features.shape[1])
        output, hidden, chunk_totals, count = run_chunk(
            model,
            features[:, start:end],
            targets[:, start:end],
            masks[:, start:end],
            hidden,
            device=device,
            optimizer=optimizer,
            loss_fn=loss_fn,
        )
        totals += chunk_totals
        elements += count
        if predictions is not None:
            predictions[:, start:end] = output.cpu().numpy()
        progress.update(1)
    check_deadline(deadline)
    return predictions, totals.tolist(), elements


def run_epoch(
    model,
    parquet,
    groups,
    *,
    batch_size,
    chunk_size,
    device,
    optimizer=None,
    progress=True,
    loss_fn=raw_mse,
    validation=True,
    on_batch=None,
    description=None,
    deadline=None,
):
    """Train or evaluate complete sequences using the dataset-global scorer.

    State updates on all rows and resets between sequences. Training excludes
    warm-up; validation also applies is_scored when validation=True. Reported MSE
    always uses raw targets. on_batch is inference-only and must consume its
    inputs before the loader reuses their buffers on a subsequent iteration.
    """
    training = optimizer is not None
    check_deadline(deadline)
    if training and on_batch is not None:
        raise ValueError("on_batch is supported only for inference")
    model.train(training)
    accumulator = None if training else GlobalAccumulator()
    squared_error, total_loss, elements = 0.0, 0.0, 0
    steps = math.ceil(len(groups) / batch_size) * math.ceil(
        SEQUENCE_LENGTH / chunk_size
    )
    with tqdm(
        total=steps,
        desc=description or ("Train" if training else "Validate"),
        unit="chunk",
        disable=not progress,
    ) as bar, torch.set_grad_enabled(training), closing(
        prefetch_batches(parquet, groups, batch_size, validation and not training)
    ) as batches:
        for batch_index, (features, targets, masks) in enumerate(batches):
            predictions, (batch_error, batch_loss), count = run_batch(
                model,
                features,
                targets,
                masks,
                chunk_size=chunk_size,
                device=device,
                optimizer=optimizer,
                loss_fn=loss_fn if training else raw_mse,
                progress=bar,
                deadline=deadline,
            )
            squared_error += batch_error
            total_loss += batch_loss
            elements += count
            if elements:
                bar.set_postfix(mse=f"{squared_error / elements:.5f}", refresh=False)
            if accumulator is not None:
                for labels, output, selected in zip(targets, predictions, masks):
                    accumulator.add(labels, output, selected)
                del labels, output, selected
            if on_batch is not None:
                start = batch_index * batch_size
                on_batch(
                    groups[start : start + len(features)],
                    features,
                    targets,
                    masks,
                    predictions,
                )
            del features, targets, masks, predictions
    if not elements:
        raise ValueError("No eligible rows in the selected sequences")
    result = {"mse": squared_error / elements, "loss": total_loss / elements}
    if accumulator is not None:
        result.update(accumulator.result())
    return result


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


def save_training_checkpoint(model, optimizer, scheduler, args, config, state, rng, *, best=False):
    """Save the latest complete epoch, including selection and random state."""
    metrics = state["history"][-1] if state["history"] else {"epoch": 0}
    training_state = {**state, "random_state": capture_random_state(rng)}
    if best:
        save_checkpoint(args.output, model, config, metrics, optimizer=optimizer,
                        scheduler=scheduler, training_state=training_state)
    save_checkpoint(args.output, model, config, metrics, optimizer=optimizer,
                    scheduler=scheduler, filename="last.pt", training_state=training_state)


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
    save_training_checkpoint(model, optimizer, scheduler, args, config, state, rng)
    settings = dict(
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        device=device,
        progress=not args.no_progress,
        deadline=deadline,
    )
    validation_has_scoring_mask = "is_scored" in valid.schema_arrow.names
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}", flush=True)
        learning_rate = optimizer.param_groups[0]["lr"]
        try:
            training = run_epoch(
                model,
                train,
                rng.permutation(train_groups).tolist(),
                optimizer=optimizer,
                loss_fn=LOSS_FUNCTIONS[args.loss],
                **settings,
            )
            validation = run_epoch(
                model,
                valid,
                valid_groups,
                validation=validation_has_scoring_mask,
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


def add_data_arguments(parser):
    """Add dataset and run-output options."""
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument(
        "--validation", type=Path, default=Path("datasets/valid.parquet")
    )
    parser.add_argument("--output", type=Path, default=Path("models/runs/gru"))
    parser.add_argument("--resume", type=Path, help="run directory or complete-epoch checkpoint")
    parser.add_argument(
        "--additional-epochs", type=positive_int,
        help="resume for this many more epochs with a fresh LR schedule and patience counter",
    )
    parser.add_argument(
        "--train-sequences", type=positive_int, help="default: all sequences"
    )
    parser.add_argument(
        "--valid-sequences", type=positive_int, help="default: all sequences"
    )


def add_baseline_arguments(parser):
    """Configure fixed random EMA features and echo-state reservoirs."""
    parser.add_argument("--ema-features", type=positive_int, default=1024)
    parser.add_argument("--ema-min-half-life", type=float, default=1.0)
    parser.add_argument("--ema-max-half-life", type=float, default=4096.0)
    parser.add_argument("--spectral-radius", type=float, default=0.9)
    parser.add_argument("--leak-rate", type=float, default=0.3)
    parser.add_argument("--input-scale", type=float, default=1.0)
    parser.add_argument(
        "--ema-spans", type=positive_int, nargs="+",
        help="EMA spans for ewma, ema_std, temporal, adaptive_ema, or gru_local "
        "(default: 64; gru_local takes one span >= 2)",
    )
    parser.add_argument(
        "--volatility-span", type=positive_int,
        help="EW span for adaptive_ema's lagged input-change volatility (default: 256)",
    )
    parser.add_argument(
        "--signed-differences-volatility", type=positive_int, default=64,
        help="EMA variance span for signed_differences (default: 64, minimum: 2); "
        "independent of --ema-spans",
    )
    parser.add_argument(
        "--lags", type=positive_int, nargs="+",
        help="past-row offsets for lags/temporal features; first row pads missing history "
        "(default: 1 for lags, none for temporal)",
    )


def add_model_arguments(parser):
    """Add model, normalization, and feature options."""
    add_baseline_arguments(parser)
    parser.add_argument(
        "--hidden-size",
        type=positive_int,
        help="model width, per branch for gru_split "
        "(default: 112 Transformer, 256 ESN, 128 recurrent/MLP)",
    )
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="gru",
        help="model architecture: GRU (default), auxiliary-conditioned GRU (gru_film), "
        "GRU with causal readout attention (gru_attention), "
        "GRU with learned TCN features (gru_tcn), "
        "separate i0+a and i1+a GRUs with a joint MLP head (gru_split), "
        "locally standardized GRU (gru_local), "
        "GRU with interlayer LayerNorm "
        "and a linear head (gru_layer_norm), LSTM, TCN, Transformer, linear, ESN, or MLP",
    )
    parser.add_argument(
        "--features",
        dest="feature_engineering",
        choices=("none", *(name for name in FEATURE_CALLBACKS if name != "combined")),
        nargs="+",
        default="none",
        help="causal GRU/LSTM/linear/MLP/TCN features; temporal appends EMA means, "
        "EMA standard deviations, and optional lags; ema_std appends only standard deviations; "
        "gru_split applies the same settings independently to both instrument branches",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="standardize inputs using all training rows, including warm-up "
        "(gru, gru_tcn, gru_split, gru_film, lstm, linear, esn, mlp; default: disabled)",
    )
    parser.add_argument(
        "--normalization-cache",
        type=Path,
        help="JSON normalization cache; requires --normalize "
        "(default: <training-file-stem>.normalization.json beside --train)",
    )
    parser.add_argument(
        "--layers",
        type=positive_int,
        default=2,
        help="recurrent layers, Transformer blocks, or MLP hidden layers (default: 2)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="model dropout probability (default: 0.1)",
    )
    parser.add_argument(
        "--attention-heads",
        type=positive_int,
        default=2,
        help="Transformer/GRU attention heads; must divide model width (default: 2)",
    )
    parser.add_argument(
        "--attention-window",
        type=positive_int,
        default=32,
        help="Transformer/GRU attention window including the current row (default: 32)",
    )
    parser.add_argument(
        "--tcn-features",
        type=positive_int,
        default=32,
        help="learned TCN feature dimension k for gru_tcn (default: 32)",
    )
    parser.add_argument(
        "--tcn-channels",
        type=positive_int,
        default=64,
        help="TCN hidden channels (default: 64)",
    )
    parser.add_argument(
        "--tcn-blocks",
        type=positive_int,
        default=4,
        help="TCN residual blocks with exponentially increasing dilation (default: 4)",
    )
    parser.add_argument(
        "--tcn-kernel-size",
        type=positive_int,
        default=3,
        help="TCN convolution kernel size (default: 3)",
    )


def add_training_arguments(parser):
    """Add optimization, batching, and runtime options."""
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=128,
        help="complete sequences per batch",
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        default=256,
        help="backpropagation window in rows",
    )
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument(
        "--time-limit-seconds",
        type=float,
        default=None,
        help="wall-clock budget for training and validation (default: unlimited); "
        "excludes setup; checked between chunks, with cleanup and saving afterward",
    )
    parser.add_argument(
        "--patience",
        type=positive_int,
        default=5,
        help="early-stopping patience; set equal to --epochs to allow the full cosine schedule",
    )
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--monitor", choices=["wp", "mse"], default="wp")
    parser.add_argument(
        "--loss",
        choices=LOSS_FUNCTIONS,
        default="weighted_clipped_mse",
        help="training objective: raw MSE (default), target-clipped MSE "
        "([-2, 2]), weighted clipped MSE, or Smooth L1 (beta=1)",
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3,
        help="AdamW weight decay (default: 1e-3)",
    )
    parser.add_argument(
        "--min-lr",
        type=float,
        default=1e-6,
        help="cosine schedule endpoint after --epochs epochs (default: 1e-6)",
    )
    parser.add_argument(
        "--no-lr-scheduler",
        action="store_true",
        help="keep the learning rate constant; early stopping still applies",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-progress", action="store_true")


def validate_training_options(args):
    """Validate numeric optimization settings."""
    time_limit = getattr(args, "time_limit_seconds", None)
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("--time-limit-seconds must be finite and positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("--learning-rate must be finite and positive")
    if not math.isfinite(args.min_delta) or args.min_delta < 0:
        raise ValueError("--min-delta must be finite and nonnegative")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("--weight-decay must be finite and nonnegative")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        raise ValueError("--dropout must be finite and in [0, 1)")
    if not math.isfinite(args.min_lr) or not 0 < args.min_lr <= args.learning_rate:
        raise ValueError(
            "--min-lr must be positive and no greater than --learning-rate"
        )


def parse_args(argv=None):
    """Parse the CLI without starting a training run."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    add_model_arguments(parser)
    add_training_arguments(parser)
    args = parser.parse_args(argv)
    try:
        if args.resume is not None:
            args = resume_arguments(parser, argv, args)
        elif args.additional_epochs is not None:
            raise ValueError("--additional-epochs requires --resume")
        validate_model_options(args)
        validate_training_options(args)
    except ValueError as error:
        parser.error(str(error))
    return args


def main():
    fit(parse_args())


if __name__ == "__main__":
    main()
