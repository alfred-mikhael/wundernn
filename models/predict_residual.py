r"""Test whether a small MLP can correct a frozen GRU's signed residuals.

From the starterpack root:
    python -m models.predict_residual --output models/runs/residual
    python -m models.predict_residual --checkpoint models/runs/residual/gru/best.pt \
        --output models/runs/residual_existing
    python -m models.predict_residual --no-train --predictions-only \
        --checkpoint models/runs/residual/gru/best.pt --output models/runs/residual_predictions

--train is split by whole sequences into GRU training (75%) and predictor
training (25%). --validation is split into equal thirds for GRU early stopping,
predictor early stopping, and final evaluation. --train-split-fractions and
--validation-split-fractions control these proportions. Every validation stage
uses need_prediction AND is_scored. Final evaluation sequences are never used
for model selection. Sequence IDs are never model features.

Without --checkpoint, models.train.fit trains a one-layer GRU using weighted
clipped MSE. A supplied checkpoint must record these same training/validation
partitions; a GRU fitted on the predictor's rows cannot be used for this test.
Reuse the same --seed, --sequences, and split fractions when reusing a GRU
checkpoint produced here. Dataset copies and unrecorded earlier experiments
cannot be checked automatically.
--no-train requires --checkpoint and guarantees that GRU training is skipped;
the residual predictor is still trained. --checkpoint alone also reuses the GRU.

The MLP receives the input to GRU.head1 (per-row hidden vectors plus processed
features) and the two raw predictions. It learns clipped truth minus RAW GRU
prediction; corrected predictions are raw prediction + strength * MLP output.
With --predictions-only, its only inputs are the two raw GRU predictions; hidden
vectors and processed inputs are not extracted or stored. The hidden layers,
sampling, loss, and selection procedure stay the same for this ablation.
The default loss weights squared residual errors by absolute clipped truth.
Only MLP parameters are optimized. All input rows, including warm-up, update
the frozen GRU and its feature state before any eligible rows are sampled.

Fitting and tuning use fixed, uniform row samples, capped by --train-rows and
--tuning-rows. Normalization is fitted on the fitting sample only. Epoch and
correction strength are selected by tuning-sample global Weighted Pearson,
including zero correction. Training always uses the full MLP correction;
the selected strength only controls evaluation. History records every candidate
strength's tuning WP and the unscaled correction RMS, even when zero wins.
Evaluation then uses ALL scored rows in the final
validation partition exactly once. RAM scales with the two sample budgets
and inference batch size; no full hidden-state cache is written.

Artifacts: config.json, samples.npz, history.csv, best.pt (residual MLP,
normalization, strength, and GRU identity), and report.json. When trained here,
the GRU and its usual training artifacts are saved in the gru/ subdirectory.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from tqdm import tqdm

from explore_features import positive_int
from models.data import select_groups
from models.feature_engineering import FEATURE_CALLBACKS
from models.architectures.gru import GRURegressor
from models.loss import clipped_mse, weighted_clipped_mse
from models.train import fit as train_gru, run_epoch
from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    WARMUP,
    GlobalAccumulator,
    validate_sequence,
    weighted_pearson,
)

LOSSES = {"clipped_mse": clipped_mse, "weighted_clipped_mse": weighted_clipped_mse}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def same_dataset(recorded, path):
    """Resolve paths saved by the starterpack CLI, including absolute paths."""
    if not recorded:
        return False
    source = Path(recorded)
    candidates = [source, Path(__file__).resolve().parents[1] / source]
    return any(
        candidate.exists() and candidate.samefile(path) for candidate in candidates
    )


def prepare_gru(args, device, partitions):
    path = args.checkpoint
    if path is None:
        # Use the existing trainer for optimization, state handling, checkpoint
        # selection, history, and plots, with a one-layer architecture.
        train_gru(
            argparse.Namespace(
                train=args.train,
                validation=args.validation,
                output=args.output / "gru",
                train_sequences=None,
                valid_sequences=None,
                hidden_size=args.gru_hidden_size,
                layers=1,
                model="gru",
                dropout=0.1,
                feature_engineering="none",
                normalize=False,
                normalization_cache=None,
                batch_size=args.gru_batch_size,
                chunk_size=args.chunk_size,
                epochs=args.gru_epochs,
                patience=args.gru_patience,
                min_delta=0.0001,
                monitor="wp",
                loss="weighted_clipped_mse",
                learning_rate=0.001,
                weight_decay=0.001,
                min_lr=1e-6,
                no_lr_scheduler=False,
                seed=args.seed,
                threads=args.threads,
                device=str(device),
                no_progress=args.no_progress,
            ),
            train_groups=partitions["gru_train"],
            valid_groups=partitions["gru_validation"],
        )
        path = args.output / "gru" / "best.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config.get("model", "gru") != "gru":
        raise ValueError("--checkpoint must contain a GRU")
    if config["features"] != FEATURE_COLUMNS or config["targets"] != list(
        TARGET_COLUMNS
    ):
        raise ValueError(
            "Checkpoint feature/target order does not match this starterpack"
        )
    if (
        not same_dataset(config.get("train"), args.train)
        or not same_dataset(config.get("validation"), args.validation)
        or sorted(config.get("train_groups", [])) != partitions["gru_train"]
        or sorted(config.get("valid_groups", [])) != partitions["gru_validation"]
    ):
        raise ValueError(
            "Checkpoint must use the recorded GRU partitions of --train and --validation. Reuse the "
            "same split settings, or omit --checkpoint to train a fresh one-layer GRU."
        )
    if config.get("loss") != "weighted_clipped_mse":
        raise ValueError(
            "GRU checkpoint must have been trained with weighted_clipped_mse"
        )
    feature_name = config.get("feature_engineering") or "none"
    callback = (
        None
        if feature_name == "none"
        else FEATURE_CALLBACKS[feature_name](**config.get("feature_parameters", {}))
    )
    gru = GRURegressor(
        config["hidden_size"], config["layers"], compute_features=callback
    )
    gru.load_state_dict(checkpoint["model_state_dict"])
    gru.requires_grad_(False).to(device).eval()
    identity = dict(
        path=str(path.resolve()),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        epoch=checkpoint["epoch"],
        trained_here=args.checkpoint is None,
        config=config,
    )
    return gru, identity


def split_sequences(parquet, fractions, names, *, seed, sequences=None, progress=True):
    available = select_groups(parquet, sequences, np.random.default_rng(seed))
    if len(available) < len(names):
        raise ValueError(
            f"Need at least {len(names)} sequences for partitions: {', '.join(names)}"
        )
    ids, seen = {}, set()
    column = parquet.schema_arrow.get_field_index("seq_ix")
    if column < 0:
        raise ValueError("Dataset has no seq_ix column")
    for group in tqdm(available, desc="Read sequence IDs", disable=not progress):
        metadata = parquet.metadata.row_group(int(group))
        if metadata.num_rows != SEQUENCE_LENGTH:
            raise ValueError("Each row group must be one complete sequence")
        stats = metadata.column(column).statistics
        if stats is not None and stats.has_min_max and stats.min == stats.max:
            seq = int(stats.min)
        else:
            values = parquet.read_row_group(int(group), columns=["seq_ix"])[
                "seq_ix"
            ].to_numpy()
            if not np.all(values == values[0]):
                raise ValueError("Multiple sequence IDs in one row group")
            seq = int(values[0])
        if seq in seen:
            raise ValueError(f"Duplicate sequence ID: {seq}")
        seen.add(seq)
        ids[int(group)] = seq
    groups = np.random.default_rng(seed).permutation(available)
    shares = len(groups) * np.asarray(fractions)
    sizes = np.maximum(1, np.floor(shares).astype(int))
    while sizes.sum() < len(groups):
        sizes[np.argmax(shares - sizes)] += 1
    while sizes.sum() > len(groups):
        sizes[np.argmax(np.where(sizes > 1, sizes - shares, -np.inf))] -= 1
    partitions = dict(zip(names, np.split(groups, np.cumsum(sizes)[:-1])))
    return {name: sorted(map(int, values)) for name, values in partitions.items()}, ids


def sample_plan(groups, limit, seed, *, validation_parquet=None):
    """Uniform sample over eligible rows; retain original within-sequence steps."""
    rows_per_sequence = SEQUENCE_LENGTH - WARMUP
    eligible = {}
    if validation_parquet is not None:
        for group in groups:
            table = validation_parquet.read_row_group(
                int(group),
                columns=[
                    "seq_ix",
                    "step_in_seq",
                    "need_prediction",
                    "is_scored",
                ],
            )
            _, need = validate_sequence(table)
            eligible[group] = np.flatnonzero(
                need & table["is_scored"].to_numpy().astype(bool)
            )
        ends = np.cumsum([len(eligible[group]) for group in groups])
    else:
        ends = np.arange(1, len(groups) + 1) * rows_per_sequence
    if not len(ends) or ends[-1] == 0:
        raise ValueError("No eligible rows in the sampling partition")
    draws = np.sort(
        np.random.default_rng(seed).choice(
            int(ends[-1]),
            min(limit, int(ends[-1])),
            replace=False,
        )
    )
    plan, start = {}, 0
    for group, end in zip(groups, ends):
        left, right = np.searchsorted(draws, [start, end])
        if right > left:
            offsets = draws[left:right] - start
            steps = (
                eligible[group][offsets]
                if validation_parquet is not None
                else WARMUP + offsets
            )
            plan[group] = (steps, np.arange(left, right))
        start = end
    return plan


@contextmanager
def capture_head(gru, callback):
    handle = gru.head1.register_forward_pre_hook(callback)
    try:
        yield
    finally:
        handle.remove()


def inference_settings(args, device):
    return dict(
        batch_size=args.inference_batch_size,
        chunk_size=args.chunk_size,
        device=device,
        progress=not args.no_progress,
    )


def collect_samples(
    gru,
    parquet,
    plan,
    args,
    device,
    description,
    *,
    validation=False,
    predictions_only=False,
):
    """Reuse run_epoch; capture only sampled rows, never a full hidden-state batch."""
    size = sum(len(steps) for steps, _ in plan.values())
    input_size = 2 if predictions_only else gru.head1.in_features + 2
    features = np.full((size, input_size), np.nan, dtype=np.float32)
    targets = np.full((size, 2), np.nan, dtype=np.float32)
    groups = list(plan)
    group_offset, step = 0, 0

    def capture(_head, inputs):
        nonlocal step
        values = inputs[0]
        width = values.shape[1]
        source, destination = [], []
        for index, group in enumerate(
            groups[group_offset : group_offset + len(values)]
        ):
            steps, indices = plan[group]
            left, right = np.searchsorted(steps, [step, step + width])
            source.extend((index * width + steps[left:right] - step).tolist())
            destination.extend(indices[left:right].tolist())
        if source:
            selected = torch.tensor(source, dtype=torch.long, device=values.device)
            features[destination, :-2] = (
                values.flatten(0, 1)
                .index_select(
                    0,
                    selected,
                )
                .detach()
                .cpu()
                .numpy()
            )
        step += width

    def consume(batch_groups, _inputs, labels, mask, predictions):
        nonlocal group_offset, step
        for index, group in enumerate(batch_groups):
            steps, destination = plan[group]
            if not mask[index, steps].all():
                raise ValueError("Sample plan includes ineligible rows")
            targets[destination] = labels[index, steps]
            features[destination, -2:] = predictions[index, steps]
        group_offset += len(batch_groups)
        step = 0

    with nullcontext() if predictions_only else capture_head(gru, capture):
        run_epoch(
            gru,
            parquet,
            groups,
            on_batch=consume,
            description=description,
            validation=validation,
            **inference_settings(args, device),
        )
    if not np.isfinite(features).all() or not np.isfinite(targets).all():
        raise FloatingPointError("Missing or nonfinite residual training examples")
    return features, targets


class ResidualMLP(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.predictions_only = input_size == len(TARGET_COLUMNS)
        self.register_buffer("mean", torch.zeros(input_size))
        self.register_buffer("scale", torch.ones(input_size))
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, len(TARGET_COLUMNS)),
        )
        # Epoch zero is exactly the uncorrected GRU, including outside training.
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, features):
        return self.network((features - self.mean) / self.scale)


def score_sample(targets, predictions):
    if not np.isfinite(predictions).all():
        raise FloatingPointError("Nonfinite corrected predictions")
    scores = {
        target: weighted_pearson(targets[:, side], predictions[:, side])
        for side, target in enumerate(TARGET_COLUMNS)
    }
    scores["weighted_pearson"] = float(np.mean(list(scores.values())))
    return scores


def predict_sample(model, features, batch_size, device):
    model.eval()
    predictions = np.empty((len(features), 2), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).to(device)
            predictions[start : start + len(batch)] = model(batch).cpu().numpy()
    return predictions


def fit_residual(fitting, tuning, args, device, identity):
    torch.manual_seed(args.seed)
    features, targets = fitting
    tune_features, tune_targets = tuning
    model = ResidualMLP(features.shape[1]).to(device)
    with torch.no_grad():
        model.mean.copy_(torch.from_numpy(features.mean(axis=0, dtype=np.float64)))
        scale = features.std(axis=0, dtype=np.float64)
        model.scale.copy_(torch.from_numpy(np.where(scale > 1e-6, scale, 1.0)))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    baseline = score_sample(tune_targets, tune_features[:, -2:])
    best, stale = baseline["weighted_pearson"], 0
    best_epoch, best_strength = 0, 0.0

    def save():
        torch.save(
            dict(
                model_state_dict=model.state_dict(),
                input_size=features.shape[1],
                epoch=best_epoch,
                strength=best_strength,
                tuning_wp=best,
                gru=identity,
                loss=args.loss,
                predictions_only=model.predictions_only,
                residual_definition="clip(target, -2, 2) - raw GRU prediction",
                feature_definition=(
                    "raw t0/t1 GRU predictions"
                    if model.predictions_only
                    else "GRU.head1 input followed by raw t0/t1 predictions"
                ),
            ),
            args.output / "best.pt",
        )

    save()
    rng = np.random.default_rng(args.seed)
    strength_fields = {
        strength: f"tuning_wp_strength_{strength}" for strength in args.strengths
    }
    print(
        "Residual training uses the full correction (strength 1); evaluation strength "
        "is selected afterward on tuning rows.",
        flush=True,
    )
    with (args.output / "history.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "epoch",
                "train_loss",
                "tuning_wp",
                "tuning_t0_wp",
                "tuning_t1_wp",
                "strength",
                "correction_rms",
                *strength_fields.values(),
            ],
        )
        writer.writeheader()
        writer.writerow(
            dict(
                epoch=0,
                train_loss=None,
                tuning_wp=best,
                tuning_t0_wp=baseline["t0"],
                tuning_t1_wp=baseline["t1"],
                strength=0,
                correction_rms=0,
                **{field: best for field in strength_fields.values()},
            )
        )
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = rng.permutation(len(features))
            loss_total = 0.0
            for start in tqdm(
                range(0, len(order), args.batch_size),
                desc=f"Residual {epoch}",
                disable=args.no_progress,
            ):
                selected = order[start : start + args.batch_size]
                inputs = torch.from_numpy(features[selected]).to(device)
                labels = torch.from_numpy(targets[selected]).to(device)
                optimizer.zero_grad(set_to_none=True)
                # This is residual MSE algebraically, with the existing loss's
                # target clipping and ORIGINAL-target weighting conventions.
                loss = LOSSES[args.loss](inputs[:, -2:] + model(inputs), labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite residual training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                optimizer.step()
                loss_total += loss.item() * len(selected)
            correction = predict_sample(model, tune_features, args.batch_size, device)
            candidates = [
                (
                    strength,
                    score_sample(
                        tune_targets, tune_features[:, -2:] + strength * correction
                    ),
                )
                for strength in args.strengths
            ]
            strength, scores = max(
                candidates, key=lambda item: item[1]["weighted_pearson"]
            )
            correction_rms = float(
                np.sqrt(np.mean(np.square(correction.astype(np.float64))))
            )
            value = scores["weighted_pearson"]
            writer.writerow(
                dict(
                    epoch=epoch,
                    train_loss=loss_total / len(features),
                    tuning_wp=value,
                    tuning_t0_wp=scores["t0"],
                    tuning_t1_wp=scores["t1"],
                    strength=strength,
                    correction_rms=correction_rms,
                    **{
                        strength_fields[s]: result["weighted_pearson"]
                        for s, result in candidates
                    },
                )
            )
            stream.flush()
            if value > best + args.min_delta:
                best, best_epoch, best_strength, stale = value, epoch, strength, 0
                save()
            else:
                stale += 1
            candidate_summary = ", ".join(
                f"{s:g}: {result['weighted_pearson']:.6f}" for s, result in candidates
            )
            print(
                f"Epoch {epoch}: train loss {loss_total / len(features):.6f}; "
                f"tuning WP {value:.6f}; selected evaluation strength {strength:g}; "
                f"gain {value - baseline['weighted_pearson']:+.6f}; "
                f"correction RMS {correction_rms:.6f}; "
                f"candidate WP by strength [{candidate_summary}]",
                flush=True,
            )
            if stale >= args.patience:
                print(
                    f"Early stopping: no tuning WP improvement greater than {args.min_delta:g} "
                    f"for {stale} epochs; best epoch {best_epoch}, WP {best:.6f}.",
                    flush=True,
                )
                break
    if best_epoch == 0:
        print(
            "Keeping the uncorrected GRU (epoch 0, strength 0): no residual checkpoint "
            "improved tuning WP beyond --min-delta.",
            flush=True,
        )
    saved = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return (
        model,
        best_strength,
        dict(
            best_epoch=best_epoch,
            strength=best_strength,
            baseline=baseline,
            corrected_wp=best,
            wp_gain=best - baseline["weighted_pearson"],
            fitting_rows=len(features),
            tuning_rows=len(tune_features),
        ),
    )


class CorrectedGRU(nn.Module):
    """Apply a fixed correction while keeping the ordinary run_epoch state API."""

    def __init__(self, gru, residual, strength):
        super().__init__()
        self.gru, self.residual, self.strength = gru, residual, strength
        self.baseline_chunks = []

    def forward(self, inputs, state=None):
        captured = []
        capture = (
            nullcontext()
            if self.residual.predictions_only
            else capture_head(
                self.gru, lambda _head, values: captured.append(values[0])
            )
        )
        with capture:
            predictions, state = self.gru(inputs, state)
        self.baseline_chunks.append(predictions.detach().cpu().numpy())
        features = (
            predictions
            if self.residual.predictions_only
            else torch.cat((captured[0], predictions), dim=-1)
        )
        return predictions + self.strength * self.residual(features), state


def evaluate(gru, residual, strength, parquet, groups, args, device):
    model = CorrectedGRU(gru, residual, strength).eval()
    baseline = GlobalAccumulator()
    squared, elements = 0.0, 0

    def consume(_groups, _inputs, targets, masks, _predictions):
        nonlocal squared, elements
        predictions = np.concatenate(model.baseline_chunks, axis=1)
        model.baseline_chunks.clear()
        for labels, output, mask in zip(targets, predictions, masks):
            baseline.add(labels, output, mask)
        errors = targets[masks].astype(np.float64) - predictions[masks]
        squared += np.square(errors).sum()
        elements += errors.size

    corrected = run_epoch(
        model,
        parquet,
        groups,
        on_batch=consume,
        description="Final evaluation",
        **inference_settings(args, device),
    )
    original = baseline.result()
    original["mse"] = float(squared / elements)
    return dict(
        baseline=original,
        corrected=corrected,
        improvement={
            key: corrected[key] - original[key]
            for key in ("t0", "t1", "weighted_pearson")
        },
    )


def run(args):
    if args.no_train and args.checkpoint is None:
        raise ValueError(
            "--no-train requires --checkpoint; only residual training will run"
        )
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new --output")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu")
    if args.train.samefile(args.validation):
        raise ValueError("Official validation must be a separate file from training")
    with pq.ParquetFile(args.train) as train, pq.ParquetFile(args.validation) as valid:
        if "is_scored" not in valid.schema_arrow.names:
            raise ValueError("--validation must include is_scored")
        training, train_ids = split_sequences(
            train,
            args.train_split_fractions,
            ("gru_train", "predictor_train"),
            seed=args.seed,
            sequences=args.sequences,
            progress=not args.no_progress,
        )
        validation, valid_ids = split_sequences(
            valid,
            args.validation_split_fractions,
            ("gru_validation", "predictor_validation", "evaluation"),
            seed=args.seed + 1,
            progress=not args.no_progress,
        )
        partitions = {**training, **validation}
        sources = {name: str(args.train.resolve()) for name in training}
        sources.update({name: str(args.validation.resolve()) for name in validation})
        args.output.mkdir(parents=True, exist_ok=True)
        # Persist the split before the potentially long GRU training run.
        config = dict(
            arguments={
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            partitions=partitions,
            partition_sources=sources,
            sequence_ids=dict(train=train_ids, validation=valid_ids),
        )
        write_json(args.output / "config.json", config)
        print(
            f"Device: {device}; partition sequences: "
            + ", ".join(f"{name}={len(groups)}" for name, groups in partitions.items()),
            flush=True,
        )
        gru, identity = prepare_gru(args, device, partitions)
        config["gru"] = identity
        write_json(args.output / "config.json", config)
        samples, manifests = {}, {}
        for index, (name, limit, parquet, scored) in enumerate(
            (
                ("predictor_train", args.train_rows, train, False),
                ("predictor_validation", args.tuning_rows, valid, True),
            )
        ):
            plan = sample_plan(
                partitions[name],
                limit,
                args.seed + index + 2,
                validation_parquet=parquet if scored else None,
            )
            manifests[name + "_groups"] = np.concatenate(
                [
                    np.full(len(steps), group, dtype=np.int64)
                    for group, (steps, _) in plan.items()
                ]
            )
            manifests[name + "_steps"] = np.concatenate(
                [steps for steps, _ in plan.values()]
            )
            samples[name] = collect_samples(
                gru,
                parquet,
                plan,
                args,
                device,
                f"Extract {name}",
                validation=scored,
                predictions_only=args.predictions_only,
            )
        np.savez_compressed(args.output / "samples.npz", **manifests)
        residual, strength, tuning = fit_residual(
            samples["predictor_train"],
            samples["predictor_validation"],
            args,
            device,
            identity,
        )
        del samples, manifests
        # Final-partition features, targets, and masks are first read here.
        evaluation = evaluate(
            gru, residual, strength, valid, partitions["evaluation"], args, device
        )
    report = dict(
        gru=identity["path"],
        predictions_only=residual.predictions_only,
        tuning=tuning,
        evaluation=evaluation,
        partitions=partitions,
        partition_sources=sources,
        official_validation=str(args.validation.resolve()),
        limitation="Dataset copies and unrecorded model-selection history are not detectable.",
    )
    write_json(args.output / "report.json", report)
    print(
        json.dumps(
            dict(
                tuning=tuning,
                evaluation=evaluation,
                report=str(args.output / "report.json"),
            ),
            indent=2,
            allow_nan=False,
        )
    )
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="otherwise train a one-layer GRU"
    )
    parser.add_argument(
        "--no-train",
        action="store_true",
        help="skip GRU training (requires --checkpoint); still train the residual MLP",
    )
    parser.add_argument(
        "--predictions-only",
        action="store_true",
        help="use only the two GRU predictions as residual MLP inputs",
    )
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument(
        "--validation", type=Path, default=Path("datasets/valid.parquet")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("models/runs/predict_residual")
    )
    parser.add_argument("--gru-epochs", type=positive_int, default=30)
    parser.add_argument("--gru-patience", type=positive_int, default=5)
    parser.add_argument("--gru-hidden-size", type=positive_int, default=128)
    parser.add_argument("--gru-batch-size", type=positive_int, default=4)
    parser.add_argument(
        "--sequences", type=positive_int, help="cap training sequences before splitting"
    )
    parser.add_argument(
        "--train-split-fractions",
        type=float,
        nargs=2,
        default=[0.75, 0.25],
        metavar=("GRU_TRAIN", "PREDICTOR_TRAIN"),
    )
    parser.add_argument(
        "--validation-split-fractions",
        type=float,
        nargs=3,
        default=[1 / 3] * 3,
        metavar=("GRU_VALID", "PREDICTOR_VALID", "EVALUATION"),
    )
    parser.add_argument("--train-rows", type=positive_int, default=250_000)
    parser.add_argument("--tuning-rows", type=positive_int, default=100_000)
    parser.add_argument("--epochs", type=positive_int, default=30)
    parser.add_argument("--patience", type=positive_int, default=5)
    parser.add_argument(
        "--batch-size", type=positive_int, default=4096, help="MLP minibatch size"
    )
    parser.add_argument("--inference-batch-size", type=positive_int, default=8)
    parser.add_argument("--chunk-size", type=positive_int, default=256)
    parser.add_argument(
        "--loss",
        choices=LOSSES,
        default="weighted_clipped_mse",
        help="residual MLP loss; GRU always uses weighted_clipped_mse",
    )
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--min-delta", type=float, default=0.00001)
    parser.add_argument(
        "--strengths", type=float, nargs="+", default=[0, 0.25, 0.5, 1.0]
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    for name in ("learning_rate", "weight_decay", "min_delta"):
        value = getattr(args, name)
        if (
            not math.isfinite(value)
            or value < 0
            or (name == "learning_rate" and value == 0)
        ):
            parser.error(f"Invalid --{name.replace('_', '-')}")
    if any(not math.isfinite(value) or value < 0 for value in args.strengths):
        parser.error("--strengths must be finite and nonnegative")
    args.strengths = sorted(set([0.0, *args.strengths]))
    if args.sequences is not None and args.sequences < 2:
        parser.error("--sequences must be at least 2")
    for name in ("train_split_fractions", "validation_split_fractions"):
        fractions = getattr(args, name)
        if any(
            not math.isfinite(value) or value <= 0 for value in fractions
        ) or not math.isclose(sum(fractions), 1.0, rel_tol=0, abs_tol=1e-8):
            parser.error(f"--{name.replace('_', '-')} must be positive and sum to 1")
        setattr(args, name, [value / sum(fractions) for value in fractions])
    run(args)


if __name__ == "__main__":
    main()
