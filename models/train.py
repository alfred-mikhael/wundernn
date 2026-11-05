"""Train a causal sequence model with AdamW and cosine learning-rate decay.

Run from the starterpack root: python -m models.train --help
Cosine annealing runs over --epochs; --patience controls early stopping only.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from explore_features import positive_int
from models.feature_engineering import FEATURE_CALLBACKS
from models.gru import GRURegressor
from models.loss import clipped_mse, raw_mse, smooth_l1, weighted_clipped_mse
from models.tcn import TCNRegressor
from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    GlobalAccumulator,
    calculate_normalization_constants,
    validate_sequence,
)

LOSS_FUNCTIONS = {
    "raw_mse": raw_mse,
    "clipped_mse": clipped_mse,
    "weighted_clipped_mse": weighted_clipped_mse,
    "smooth_l1": smooth_l1,
}

MODELS = {
    "gru": GRURegressor,
    "tcn": TCNRegressor,
}


def select_groups(parquet, count, rng):
    total = parquet.num_row_groups
    if not total:
        raise ValueError("Dataset has no sequences")
    if count is not None and count > total:
        raise ValueError(f"Requested {count} sequences, but dataset contains {total}")
    return np.sort(rng.choice(total, count or total, replace=False)).tolist()


def load_batch(parquet, groups, validation, buffers=None):
    columns = [
        "seq_ix",
        "step_in_seq",
        "need_prediction",
        *FEATURE_COLUMNS,
        *TARGET_COLUMNS,
    ]
    if validation:
        columns.append("is_scored")
    if not len(groups):
        raise ValueError("Cannot load an empty batch")
    if buffers is None:
        shape = (len(groups), SEQUENCE_LENGTH)
        buffers = (
            np.empty((*shape, len(FEATURE_COLUMNS)), dtype=np.float32),
            np.empty((*shape, len(TARGET_COLUMNS)), dtype=np.float32),
            np.empty(shape, dtype=bool),
        )
    features, targets, masks = (array[: len(groups)] for array in buffers)
    for index, group in enumerate(groups):
        table = parquet.read_row_group(int(group), columns=columns)
        _, need = validate_sequence(table)
        x, y = features[index], targets[index]
        for column, name in enumerate(FEATURE_COLUMNS):
            x[:, column] = table[name].to_numpy()
        for column, name in enumerate(TARGET_COLUMNS):
            y[:, column] = table[name].to_numpy()
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Nonfinite data in row group {group}")
        masks[index] = (
            need & table["is_scored"].to_numpy().astype(bool) if validation else need
        )
    return features, targets, masks


def prefetch_batches(parquet, groups, batch_size, validation):
    """Alternate two buffers; a yielded batch is valid until the next iteration."""
    if not len(groups):
        return
    buffers = [None, None]
    with ThreadPoolExecutor(max_workers=1) as loader:
        future = loader.submit(load_batch, parquet, groups[:batch_size], validation)
        slot = 0
        for offset in range(0, len(groups), batch_size):
            batch = future.result()
            buffers[slot] = batch
            next_offset = offset + batch_size
            if next_offset < len(groups):
                future = loader.submit(
                    load_batch,
                    parquet,
                    groups[next_offset : next_offset + batch_size],
                    validation,
                    buffers[1 - slot],
                )
            yield batch
            slot = 1 - slot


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
):
    """Carry hidden state across chunks, detach for training, reset per batch.

    Training loss and raw MSE use all non-warm-up rows. Validation MSE and global WP use
    need_prediction AND is_scored. Every input row still updates hidden state.
    The selected loss only affects training; reported MSE always uses raw targets.
    Inference with validation=False reads training masks without is_scored.
    on_batch(groups, inputs, targets, mask, predictions) consumes each inference
    batch before loader buffers are reused; it must not retain input-array views.
    """
    training = optimizer is not None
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
        for batch_index, (x, y, mask) in enumerate(batches):
            hidden = None
            predictions = np.empty_like(y) if not training else None
            batch_totals = torch.zeros(2, dtype=torch.float64, device=device)
            for start in range(0, SEQUENCE_LENGTH, chunk_size):
                end = min(start + chunk_size, SEQUENCE_LENGTH)
                inputs = torch.from_numpy(x[:, start:end]).to(device)
                labels = torch.from_numpy(y[:, start:end]).to(device)
                # Determine indices on CPU: CUDA boolean indexing has a dynamic
                # output size and otherwise introduces an implicit synchronization.
                indices = np.flatnonzero(mask[:, start:end].reshape(-1))
                selected = torch.from_numpy(indices).to(device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                output, hidden = model(inputs, hidden)
                if not torch.isfinite(output).all():
                    raise FloatingPointError("Model produced nonfinite predictions")
                if indices.size:
                    selected_output = output.reshape(
                        -1, len(TARGET_COLUMNS)
                    ).index_select(0, selected)
                    selected_labels = labels.reshape(
                        -1, len(TARGET_COLUMNS)
                    ).index_select(0, selected)
                    loss = (loss_fn if training else raw_mse)(
                        selected_output, selected_labels
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite loss")
                    errors = (selected_output.detach() - selected_labels).square()
                    batch_totals[0] += errors.double().sum()
                    batch_totals[1] += loss.detach().double() * errors.numel()
                    elements += errors.numel()
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 1.0, error_if_nonfinite=True
                        )
                        optimizer.step()
                    del loss, errors, selected_output, selected_labels
                if training:
                    hidden = hidden.detach()
                else:
                    predictions[:, start:end] = output.cpu().numpy()
                bar.update(1)
            batch_error, batch_loss = batch_totals.tolist()
            squared_error += batch_error
            total_loss += batch_loss
            if elements:
                bar.set_postfix(mse=f"{squared_error / elements:.5f}", refresh=False)
            if accumulator is not None:
                for labels, output, selected in zip(y, predictions, mask):
                    accumulator.add(labels, output, selected)
            if on_batch is not None:
                start_group = batch_index * batch_size
                on_batch(groups[start_group:start_group + len(x)], x, y, mask, predictions)
            # Drop CPU views before the loader reuses this buffer.
            del inputs, labels, selected, output, hidden, predictions, x, y, mask
    if not elements:
        raise ValueError("No eligible rows in the selected sequences")
    result = {"mse": squared_error / elements, "loss": total_loss / elements}
    if accumulator is not None:
        result.update(accumulator.result())
    return result


def write_history(output, history):
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(epochs, [r["train_mse"] for r in history], "o-", label="Training")
    axes[0].plot(
        epochs,
        [r["valid_mse"] for r in history],
        "o-",
        label="Validation (scored rows)",
    )
    axes[0].set(ylabel="MSE", xlabel="Epoch", title="Loss")
    axes[0].legend()
    axes[1].plot(epochs, [r["valid_wp"] for r in history], "o-")
    axes[1].set(
        ylabel="Global Weighted Pearson", xlabel="Epoch", title="Validation score"
    )
    axes[2].step(epochs, [r["learning_rate"] for r in history], where="post")
    axes[2].set(
        ylabel="Learning rate", xlabel="Epoch", title="Learning rate used", yscale="log"
    )
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=150)
    plt.close(figure)


def fit(args):
    if args.train.resolve() == args.validation.resolve():
        raise ValueError("Training and validation must use different files")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new --output")
    if args.normalize:
        if args.normalization_cache is None:
            args.normalization_cache = args.train.with_suffix(".normalization.json")
        if args.normalization_cache.resolve() in (args.train.resolve(), args.validation.resolve()):
            raise ValueError("Normalization cache must differ from training and validation files")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    rng = np.random.default_rng(args.seed)
    with pq.ParquetFile(args.train) as train, pq.ParquetFile(args.validation) as valid:
        train_groups = select_groups(train, args.train_sequences, rng)
        valid_groups = select_groups(valid, args.valid_sequences, rng)
        compute_features = (
            None if args.feature_engineering == "none"
            else FEATURE_CALLBACKS[args.feature_engineering]()
        )
        config = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        config.update(
            optimizer="Adam",
            lr_scheduler="constant" if args.no_lr_scheduler else "cosine",
            device=str(device),
            train_groups=train_groups,
            valid_groups=valid_groups,
            features=FEATURE_COLUMNS,
            targets=list(TARGET_COLUMNS),
        )
        config.update(
            model_input_count=(
                len(FEATURE_COLUMNS) if compute_features is None
                else compute_features.output_size
            ),
            feature_parameters=(
                {"span": compute_features.span} if args.feature_engineering == "ewma" else {}
            ),
        )
        if args.feature_engineering == "ewma":
            config.update(
                ewma_features=list(FEATURE_COLUMNS),
                ewma_span=compute_features.span,
                ewma_feature_definition="x_t - EWMA_t; current row included",
            )
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        if args.model == "tcn":
            model_kwargs = dict(
                channels=args.tcn_channels,
                num_blocks=args.tcn_blocks,
                kernel_size=args.tcn_kernel_size,
                dropout=args.dropout,
            )
        else:
            model_kwargs = dict(
                hidden_size=args.hidden_size,
                num_layers=args.layers,
                dropout=args.dropout,
                compute_features=compute_features,
            )
        if args.normalize:
            print(f"Loading or calculating normalization constants: {args.normalization_cache}", flush=True)
            model_kwargs["normalization_constants"] = calculate_normalization_constants(
                args.train, cache_path=args.normalization_cache
            )
        model = MODELS[args.model](**model_kwargs).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
        )
        scheduler = (
            None
            if args.no_lr_scheduler
            else torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=args.epochs,
                eta_min=args.min_lr,
            )
        )
        best, stale, history = None, 0, []
        print(
            f"Device: {device}; train: {len(train_groups)} sequences; validation: {len(valid_groups)}"
        )
        settings = dict(
            batch_size=args.batch_size,
            chunk_size=args.chunk_size,
            device=device,
            progress=not args.no_progress,
        )
        for epoch in range(1, args.epochs + 1):
            print(f"Epoch {epoch}/{args.epochs}", flush=True)
            learning_rate = optimizer.param_groups[0]["lr"]
            order = rng.permutation(train_groups).tolist()
            training = run_epoch(
                model,
                train,
                order,
                optimizer=optimizer,
                loss_fn=LOSS_FUNCTIONS[args.loss],
                **settings,
            )
            validation = run_epoch(model, valid, valid_groups, **settings)
            row = dict(
                epoch=epoch,
                train_loss=training["loss"],
                train_mse=training["mse"],
                valid_mse=validation["mse"],
                valid_wp=validation["weighted_pearson"],
                valid_t0_wp=validation["t0"],
                valid_t1_wp=validation["t1"],
                learning_rate=learning_rate,
            )
            history.append(row)
            # Negate MSE so both checkpoint monitors use the same higher-is-better rule.
            value = row["valid_wp"] if args.monitor == "wp" else -row["valid_mse"]
            if scheduler is not None:
                scheduler.step()
            row["next_learning_rate"] = optimizer.param_groups[0]["lr"]
            if row["next_learning_rate"] < learning_rate:
                print(
                    f"Cosine annealing: learning rate {learning_rate:g} -> "
                    f"{row['next_learning_rate']:g}",
                    flush=True,
                )
            improved = best is None or value > best + args.min_delta
            if improved:
                best, stale = value, 0
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": config,
                        "epoch": epoch,
                        "metrics": row,
                    },
                    args.output / "best.pt",
                )
            else:
                stale += 1
            write_history(args.output, history)
            print(
                f"Train loss ({args.loss}) {row['train_loss']:.6f}; "
                f"train MSE {row['train_mse']:.6f}; validation MSE {row['valid_mse']:.6f}; "
                f"Global WP {row['valid_wp']:.6f}; LR {learning_rate:g}; "
                f"patience {stale}/{args.patience}",
                flush=True,
            )
            if stale >= args.patience:
                print(f"Early stopping on validation {args.monitor}.")
                break
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument(
        "--validation", type=Path, default=Path("datasets/valid.parquet")
    )
    parser.add_argument("--output", type=Path, default=Path("models/runs/gru"))
    parser.add_argument(
        "--train-sequences", type=positive_int, help="default: all sequences"
    )
    parser.add_argument(
        "--valid-sequences", type=positive_int, help="default: all sequences"
    )
    parser.add_argument("--hidden-size", type=positive_int, default=128)
    parser.add_argument(
        "--model",
        choices=MODELS,
        default="gru",
        help="model architecture: GRU (default) or TCN",
    )
    parser.add_argument(
        "--features",
        dest="feature_engineering",
        choices=("none", *FEATURE_CALLBACKS),
        default="none",
        help="causal GRU features: none (default), span-64 EWMA deviations, "
        "or group update flags and ages; replaces --model gru_ewma with --features ewma",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="standardize GRU inputs using all rows of --train, including warm-up "
        "(only supported with --model gru; default: disabled)",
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
        help="GRU layers (default: 2; use 1 to match the previous EWMA experiment)",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
        help="model dropout probability (default: 0.1)",
    )
    parser.add_argument(
        "--tcn-channels", type=positive_int, default=64,
        help="TCN hidden channels (default: 64)",
    )
    parser.add_argument(
        "--tcn-blocks", type=positive_int, default=4,
        help="TCN residual blocks with exponentially increasing dilation (default: 4)",
    )
    parser.add_argument(
        "--tcn-kernel-size", type=positive_int, default=3,
        help="TCN convolution kernel size (default: 3)",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=4,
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
        default="raw_mse",
        help="training objective: raw MSE (default), target-clipped MSE "
        "([-2, 2]), weighted clipped MSE, or Smooth L1 (beta=1)",
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-3,
        help="Adam weight decay (default: 1e-3)",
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
    args = parser.parse_args()
    if args.normalization_cache is not None and not args.normalize:
        parser.error("--normalization-cache requires --normalize")
    if args.normalize and args.model != "gru":
        parser.error("--normalize is only supported with --model gru")
    if args.feature_engineering != "none" and args.model != "gru":
        parser.error("--features is only supported with --model gru")
    if args.tcn_kernel_size < 2:
        parser.error("--tcn-kernel-size must be at least 2")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not math.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("--min-delta must be finite and nonnegative")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        parser.error("--dropout must be finite and in [0, 1)")
    if not math.isfinite(args.min_lr) or not 0 < args.min_lr <= args.learning_rate:
        parser.error("--min-lr must be positive and no greater than --learning-rate")
    fit(args)


if __name__ == "__main__":
    main()
