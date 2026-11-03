"""Train a GRU with chunked backpropagation and sequence-global validation WP.

Run from the starterpack root: python -m models.train --help
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

from explore_features import positive_int
from models.gru import GRURegressor
from utils import FEATURE_COLUMNS, TARGET_COLUMNS, SEQUENCE_LENGTH, GlobalAccumulator, validate_sequence


def select_groups(parquet, count, rng):
    total = parquet.num_row_groups
    if not total:
        raise ValueError("Dataset has no sequences")
    if count is not None and count > total:
        raise ValueError(f"Requested {count} sequences, but dataset contains {total}")
    return np.sort(rng.choice(total, count or total, replace=False)).tolist()


def load_batch(parquet, groups, validation):
    columns = ["seq_ix", "step_in_seq", "need_prediction", *FEATURE_COLUMNS, *TARGET_COLUMNS]
    if validation:
        columns.append("is_scored")
    features, targets, masks = [], [], []
    for group in groups:
        table = parquet.read_row_group(int(group), columns=columns)
        _, need = validate_sequence(table)
        x = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        y = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Nonfinite data in row group {group}")
        mask = need & table["is_scored"].to_numpy().astype(bool) if validation else need
        features.append(x)
        targets.append(y)
        masks.append(mask)
    return np.stack(features), np.stack(targets), np.stack(masks)


def run_epoch(model, parquet, groups, *, batch_size, chunk_size, device,
              optimizer=None, progress=True):
    """Carry hidden state across chunks, detach for training, reset per batch.

    Training MSE uses all non-warm-up rows. Validation MSE and global WP use
    need_prediction AND is_scored. Every input row still updates hidden state.
    """
    training = optimizer is not None
    model.train(training)
    accumulator = None if training else GlobalAccumulator()
    squared_error, elements = 0.0, 0
    steps = math.ceil(len(groups) / batch_size) * math.ceil(SEQUENCE_LENGTH / chunk_size)
    with tqdm(total=steps, desc="Train" if training else "Validate", unit="chunk",
              disable=not progress) as bar, torch.set_grad_enabled(training):
        for offset in range(0, len(groups), batch_size):
            x, y, mask = load_batch(parquet, groups[offset:offset + batch_size], not training)
            hidden = None
            predictions = np.empty_like(y) if not training else None
            for start in range(0, SEQUENCE_LENGTH, chunk_size):
                end = min(start + chunk_size, SEQUENCE_LENGTH)
                inputs = torch.from_numpy(x[:, start:end]).to(device)
                labels = torch.from_numpy(y[:, start:end]).to(device)
                selected = torch.from_numpy(mask[:, start:end]).to(device)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                output, hidden = model(inputs, hidden)
                if not torch.isfinite(output).all():
                    raise FloatingPointError("Model produced nonfinite predictions")
                if selected.any():
                    errors = (output[selected] - labels[selected]).square()
                    loss = errors.mean()
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite MSE loss")
                    squared_error += errors.detach().double().sum().item()
                    elements += errors.numel()
                    if training:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                                       error_if_nonfinite=True)
                        optimizer.step()
                if training:
                    hidden = hidden.detach()
                else:
                    predictions[:, start:end] = output.cpu().numpy()
                bar.update(1)
                if elements:
                    bar.set_postfix(mse=f"{squared_error / elements:.5f}", refresh=False)
            if accumulator is not None:
                for labels, output, selected in zip(y, predictions, mask):
                    accumulator.add(labels, output, selected)
    if not elements:
        raise ValueError("No eligible rows in the selected sequences")
    result = {"mse": squared_error / elements}
    if accumulator is not None:
        result.update(accumulator.result())
    return result


def write_history(output, history):
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [r["train_mse"] for r in history], "o-", label="Training")
    axes[0].plot(epochs, [r["valid_mse"] for r in history], "o-", label="Validation (scored rows)")
    axes[0].set(ylabel="MSE", xlabel="Epoch", title="Loss")
    axes[0].legend()
    axes[1].plot(epochs, [r["valid_wp"] for r in history], "o-")
    axes[1].set(ylabel="Global Weighted Pearson", xlabel="Epoch", title="Validation score")
    for axis in axes:
        axis.grid(alpha=.25)
    figure.tight_layout()
    figure.savefig(output / "learning_curves.png", dpi=150)
    plt.close(figure)


def fit(args):
    if args.train.resolve() == args.validation.resolve():
        raise ValueError("Training and validation must use different files")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new --output")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    with pq.ParquetFile(args.train) as train, pq.ParquetFile(args.validation) as valid:
        train_groups = select_groups(train, args.train_sequences, rng)
        valid_groups = select_groups(valid, args.valid_sequences, rng)
        config = {key: str(value) if isinstance(value, Path) else value
                  for key, value in vars(args).items()}
        config.update(device=str(device), train_groups=train_groups, valid_groups=valid_groups,
                      features=FEATURE_COLUMNS, targets=list(TARGET_COLUMNS), loss="MSE")
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        model = GRURegressor(args.hidden_size, args.layers).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        best, stale, history = None, 0, []
        print(f"Device: {device}; train: {len(train_groups)} sequences; validation: {len(valid_groups)}")
        settings = dict(batch_size=args.batch_size, chunk_size=args.chunk_size,
                        device=device, progress=not args.no_progress)
        for epoch in range(1, args.epochs + 1):
            print(f"Epoch {epoch}/{args.epochs}", flush=True)
            order = rng.permutation(train_groups).tolist()
            training = run_epoch(model, train, order, optimizer=optimizer, **settings)
            validation = run_epoch(model, valid, valid_groups, **settings)
            row = dict(epoch=epoch, train_mse=training["mse"], valid_mse=validation["mse"],
                       valid_wp=validation["weighted_pearson"],
                       valid_t0_wp=validation["t0"], valid_t1_wp=validation["t1"])
            history.append(row)
            value = row["valid_wp"] if args.monitor == "wp" else -row["valid_mse"]
            improved = best is None or value > best + args.min_delta
            if improved:
                best, stale = value, 0
                torch.save({"model_state_dict": model.state_dict(), "config": config,
                            "epoch": epoch, "metrics": row}, args.output / "best.pt")
            else:
                stale += 1
            write_history(args.output, history)
            print(f"Train MSE {row['train_mse']:.6f}; validation MSE {row['valid_mse']:.6f}; "
                  f"Global WP {row['valid_wp']:.6f}; patience {stale}/{args.patience}", flush=True)
            if stale >= args.patience:
                print(f"Early stopping on validation {args.monitor}.")
                break
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument("--validation", type=Path, default=Path("datasets/valid.parquet"))
    parser.add_argument("--output", type=Path, default=Path("models/runs/gru"))
    parser.add_argument("--train-sequences", type=positive_int, help="default: all sequences")
    parser.add_argument("--valid-sequences", type=positive_int, help="default: all sequences")
    parser.add_argument("--hidden-size", type=positive_int, default=128)
    parser.add_argument("--layers", type=positive_int, default=1)
    parser.add_argument("--batch-size", type=positive_int, default=4, help="complete sequences per batch")
    parser.add_argument("--chunk-size", type=positive_int, default=256, help="backpropagation window in rows")
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument("--patience", type=positive_int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--monitor", choices=["wp", "mse"], default="wp")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not math.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("--min-delta must be finite and nonnegative")
    fit(args)


if __name__ == "__main__":
    main()
