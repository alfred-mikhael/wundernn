"""Train two CPU LightGBM models on rows from random sequences at each stage.

From the starterpack root:
    python -m pip install -r models/requirements-lightgbm.txt
    python -m models.train_lightgbm --output models/runs/lightgbm

Defaults: 500 random sequences with 4,000 random rows each per stage,
250K fixed validation rows,
10 stages of 100 additional trees per target. Staged resampling is an approximation
to full-data boosting, not neural-network epochs. Samples can overlap across
stages. Sequences and rows within them are sampled without replacement. The row
budget is divided evenly among selected sequences (at most one row difference).
Smaller datasets use fewer sequences, capped by the eligible rows available.
Validation remains a uniform row sample across all validation sequences. Inputs
contain the original 112 features plus span-8 and span-64 EWMA deviations for
six selected features. Warm-up rows initialize each sequence's causal EWMAs.

The Linux CLI caps process virtual memory at 10 decimal GB before numerical
imports. CPU only: no VRAM is used. Row counts and histogram memory are bounded;
oversized configurations fail allocation rather than exceed the process limit.
The limit applies to this process, not unrelated programs or OS filesystem cache.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import sys


MEMORY_LIMIT_BYTES = 10_000_000_000
MAX_TRAIN_SEQUENCES = 100
DEFAULT_SEQUENCES_PER_STAGE = 500
MAX_TRAIN_ROWS = 2_000_000
MAX_VALID_ROWS = 250_000


def limit_memory():
    """Use Linux RLIMIT_AS: a stricter bound than resident process memory."""
    if sys.platform != "linux":
        raise RuntimeError("The bounded-memory CLI currently requires Linux RLIMIT_AS")
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limits = [MEMORY_LIMIT_BYTES, *[v for v in (soft, hard) if v != resource.RLIM_INFINITY]]
    limit = min(limits)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    return limit


# Establish the CLI limit before NumPy, Arrow or LightGBM reserve address space.
# Importing this module for tests has no process-wide side effects.
if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    limit_memory()

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from explore_features import positive_int
from models.lightgbm_features import (
    EWMA_FEATURES, EWMA_SPANS, MODEL_FEATURE_COLUMNS, engineer_sequence,
)
from models.lightgbm_model import LightGBMRegressor
from utils import (
    FEATURE_COLUMNS, TARGET_COLUMNS, METRIC_CLIP, SEQUENCE_LENGTH, WARMUP, GlobalAccumulator,
    validate_sequence, weighted_pearson,
)

def read_sequence(parquet, group, validation, values=True):
    columns = ["seq_ix", "step_in_seq", "need_prediction"]
    if validation:
        columns.append("is_scored")
    if values:
        columns.extend([*FEATURE_COLUMNS, *TARGET_COLUMNS])
    table = parquet.read_row_group(int(group), columns=columns, use_threads=False)
    _, mask = validate_sequence(table)
    if validation:
        mask &= table["is_scored"].to_numpy().astype(bool)
    return table, mask


def eligible_counts(path, validation, progress=True):
    """Read masks only; memory use is independent of the total dataset size."""
    with pq.ParquetFile(path) as parquet:
        counts = []
        for group in tqdm(range(parquet.num_row_groups), desc=f"Count {path.name}",
                          disable=not progress):
            _, mask = read_sequence(parquet, group, validation, values=False)
            counts.append(int(mask.sum()))
    if not sum(counts):
        raise ValueError(f"No eligible rows in {path}")
    return np.array(counts, dtype=np.int64)


def sample_row_indices(counts, row_limit, seed, *, sequence_limit=None):
    """Yield random eligible-row offsets, optionally balancing a sequence subset.

    With sequence_limit, choose sequences uniformly and divide the row budget
    equally among them; randomly assign any remainder. Short sequences are
    capped at their eligible count without topping up from other sequences.
    Without sequence_limit, sample uniformly over the whole eligible population.
    """
    rng = np.random.default_rng(seed)
    remaining_population = int(counts.sum())
    remaining_sample = min(row_limit, remaining_population)
    if remaining_sample <= 0:
        raise ValueError("No eligible rows or nonpositive row limit")
    if sequence_limit is not None:
        if sequence_limit <= 0:
            raise ValueError("Sequence limit must be positive")
        eligible = np.flatnonzero(counts)
        groups = np.sort(rng.choice(eligible, min(sequence_limit, len(eligible), row_limit), replace=False))
        per_group, remainder = divmod(row_limit, len(groups))
        extra = np.zeros(len(groups), dtype=np.int64)
        if remainder:
            extra[rng.choice(len(groups), remainder, replace=False)] = 1
        for group, bonus in zip(groups, extra):
            take = min(int(counts[group]), per_group + int(bonus))
            yield int(group), np.sort(rng.choice(int(counts[group]), take, replace=False))
        return
    for group, count in enumerate(counts):
        count = int(count)
        if not remaining_sample:
            break
        if not count:
            continue
        take = (remaining_sample if count == remaining_population else
                int(rng.hypergeometric(count, remaining_population - count, remaining_sample)))
        remaining_population -= count
        remaining_sample -= take
        if take:
            yield group, np.sort(rng.choice(count, take, replace=False))


def sample_manifest(counts, selections, seed, validation, sequence_limit, digest):
    """Describe sampled rows consistently for cached and live inference paths."""
    return {
        "seed": seed, "rows": sum(len(indices) for _, indices in selections),
        "eligible_rows": int(counts.sum()),
        "row_group_counts": [[group, len(indices)] for group, indices in selections],
        "row_selection_sha256": digest.hexdigest(),
        "selection": ("uniform eligible rows without replacement" if sequence_limit is None else
                      "uniform sequence subset; balanced random eligible rows per selected sequence"),
        "sequence_limit": sequence_limit,
        "mask": "need_prediction AND is_scored" if validation else "need_prediction",
    }


def sample_rows(path, counts, row_limit, seed, validation, progress=True, *,
                transform=None, feature_columns=None, cached=False,
                sequence_limit=None, cached_label_columns=None):
    """Sample eligible rows, optionally from a bounded random sequence subset.

    Conditional hypergeometric draws allocate each sequence's sample size without
    building a permutation of the full dataset. Subsequent within-sequence draws
    are uniform. A fresh seed defines each stage; no target-based selection occurs.
    Zero counts exclude groups. An optional transform(raw, targets) returns full
    sequence features and labels, preserving causal context before row selection.
    cached=True reads original/hidden inputs and residual labels directly from
    a complete residual cache; no source file or feature transform is used.
    cached_label_columns optionally includes cached predictions and weights.
    sequence_limit uses balanced rows from that many random eligible sequences;
    only those sequences are read. The default samples across all sequences.
    """
    if cached and (transform is not None or validation):
        raise ValueError("Residual caches contain already-transformed training rows only")
    selections = list(sample_row_indices(counts, row_limit, seed, sequence_limit=sequence_limit))
    sample_size = sum(len(indices) for _, indices in selections)
    feature_columns = MODEL_FEATURE_COLUMNS if feature_columns is None else feature_columns
    features = np.empty((sample_size, len(feature_columns)), dtype=np.float32)
    label_columns = cached_label_columns or [f"residual_{target}" for target in TARGET_COLUMNS]
    targets = np.empty((sample_size, len(label_columns) if cached else len(TARGET_COLUMNS)), dtype=np.float32)
    digest, offset = hashlib.sha256(), 0
    with pq.ParquetFile(path) as parquet:
        if len(counts) != parquet.num_row_groups:
            raise ValueError("Sequence count changed after reading masks")
        for group, indices in tqdm(selections, desc=f"Sample {path.name}",
                                    unit="sequence", disable=not progress):
            take = len(indices)
            end = offset + take
            if cached:
                columns = ["step_in_seq", "original_state", "hidden_state", *label_columns]
                table = parquet.read_row_group(group, columns=columns, use_threads=False)
                if table.num_rows != counts[group]:
                    raise ValueError("Cache row count does not match the training population")
                selected = table["step_in_seq"].to_numpy()[indices]
                original = table["original_state"].combine_chunks().values.to_numpy().reshape(
                    table.num_rows, len(FEATURE_COLUMNS))
                hidden = table["hidden_state"].combine_chunks().values.to_numpy().reshape(
                    table.num_rows, len(feature_columns) - len(FEATURE_COLUMNS))
                features[offset:end, :len(FEATURE_COLUMNS)] = original[indices]
                features[offset:end, len(FEATURE_COLUMNS):] = hidden[indices]
                for side, column in enumerate(label_columns):
                    targets[offset:end, side] = table[column].to_numpy()[indices]
            else:
                table, mask = read_sequence(parquet, group, validation)
                eligible = np.flatnonzero(mask)
                if len(eligible) != counts[group]:
                    raise ValueError("Scoring masks changed after counting rows")
                selected = eligible[indices]
                raw = np.column_stack([table[name].to_numpy() for name in FEATURE_COLUMNS])
                labels = np.column_stack([table[name].to_numpy() for name in TARGET_COLUMNS])
                if transform is None:
                    transformed = engineer_sequence(raw)
                else:
                    transformed, labels = transform(raw, labels)
                features[offset:end] = transformed[selected]
                targets[offset:end] = labels[selected]
            if not np.isfinite(features[offset:end]).all() or not np.isfinite(targets[offset:end]).all():
                raise ValueError(f"Nonfinite sampled data in row group {group}")
            digest.update(np.asarray([group], dtype="<i8").tobytes())
            digest.update(selected.astype("<i4").tobytes())
            offset = end
    if offset != len(features):
        raise ValueError("Could not fill the requested sample")
    return features, targets, sample_manifest(counts, selections, seed, validation, sequence_limit, digest)


def sample_sequences(path, sequence_limit, seed, progress=True):
    """Choose whole sequences; retain every row eligible for training in each."""
    rng = np.random.default_rng(seed)
    with pq.ParquetFile(path) as parquet:
        if not parquet.num_row_groups:
            raise ValueError("Training dataset has no sequences")
        groups = np.sort(rng.choice(parquet.num_row_groups,
                                    min(sequence_limit, parquet.num_row_groups), replace=False))
        rows_per_sequence = SEQUENCE_LENGTH - WARMUP
        features = np.empty((len(groups) * rows_per_sequence,
                             len(MODEL_FEATURE_COLUMNS)), dtype=np.float32)
        targets = np.empty((len(features), len(TARGET_COLUMNS)), dtype=np.float32)
        sequences = []
        for index, group in enumerate(tqdm(groups, desc="Load training sequences",
                                           disable=not progress)):
            table, mask = read_sequence(parquet, group, validation=False)
            destination = slice(index * rows_per_sequence, (index + 1) * rows_per_sequence)
            raw = np.column_stack([table[name].to_numpy() for name in FEATURE_COLUMNS])
            features[destination] = engineer_sequence(raw)[mask]
            for column, name in enumerate(TARGET_COLUMNS):
                targets[destination, column] = table[name].to_numpy()[mask]
            if not np.isfinite(features[destination]).all() or not np.isfinite(targets[destination]).all():
                raise ValueError(f"Nonfinite training data in row group {group}")
            sequences.append(dict(row_group=int(group), seq_ix=int(table["seq_ix"][0].as_py()),
                                  rows=SEQUENCE_LENGTH, training_rows=rows_per_sequence))
    return features, targets, {
        "seed": seed, "rows": len(features), "sequences": sequences,
        "selection": "complete sequences without replacement within a stage",
        "training_mask": "need_prediction; all 19901 non-warm-up rows per selected sequence",
    }


def labels_and_weights(targets, loss):
    labels = np.array(targets, dtype=np.float32, copy=True)
    if loss != "raw_mse":
        np.clip(labels, -METRIC_CLIP, METRIC_CLIP, out=labels)
    weights = np.abs(labels) if loss == "weighted_clipped_mse" else None
    if weights is not None and not np.any(weights):
        raise ValueError("Sample has zero total target weight; increase --train-rows")
    return labels, weights


def wp_metric(predictions, dataset):
    return "global_wp", weighted_pearson(dataset.get_label(), predictions), True


def checkpoint_callback(state, target, stage, args, writer, stream, *,
                        metric_name="valid_sample_wp", higher_is_better=True,
                        selection_metric=None, log_weighted_mse=False):
    """Track the global best and patience across calls to lgb.train, per target."""
    def callback(env):
        results = {(dataset, metric): value for dataset, metric, value, *_ in env.evaluation_result_list}
        score = (env.evaluation_result_list[0][2] if selection_metric is None else
                 results["fixed_tuning_sample", selection_metric])
        if not math.isfinite(score):
            raise FloatingPointError("Nonfinite tuning score")
        iteration = env.iteration + 1
        row = dict(target=target, stage=stage, iteration=iteration, **{metric_name: score})
        if log_weighted_mse:
            row.update(training_weighted_mse=results["training_sample", "l2"],
                       validation_tuning_weighted_mse=results["fixed_tuning_sample", "l2"])
            if not all(math.isfinite(row[key]) for key in
                       ("training_weighted_mse", "validation_tuning_weighted_mse")):
                raise FloatingPointError("Nonfinite weighted MSE")
            if not args.no_progress:
                print(f"{target} stage={stage} iteration={iteration} "
                      f"training_weighted_mse={row['training_weighted_mse']:.8f} "
                      f"validation_tuning_weighted_mse={row['validation_tuning_weighted_mse']:.8f} "
                      f"{metric_name}={score:.8f}", flush=True)
        writer.writerow(row)
        stream.flush()
        direction = 1 if higher_is_better else -1
        if (state["best_score"] is None
                or direction * (score - state["best_score"]) > args.min_delta):
            state.update(best_score=score, best_iteration=iteration, stale_rounds=0)
            env.model.save_model(str(args.output / f"{target}.txt"), num_iteration=iteration)
        else:
            state["stale_rounds"] += 1
        if state["stale_rounds"] >= args.patience:
            state["stopped"] = True
            # The on-disk checkpoint is the true global best, which may be from
            # an earlier stage. Stop at the current iteration, then load that file.
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list)
    callback.order = 30
    return callback


def evaluate(model, path, threads=1, progress=True):
    """Stream full validation through the official masked GlobalAccumulator."""
    accumulator = GlobalAccumulator()
    squared_error, elements = 0.0, 0
    with pq.ParquetFile(path) as parquet:
        for group in tqdm(range(parquet.num_row_groups), desc="Full validation",
                          disable=not progress):
            table, mask = read_sequence(parquet, group, validation=True)
            features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS])
            targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS])
            predictions = model.predict_sequence(features, threads=threads)
            accumulator.add(targets, predictions, mask)
            errors = targets[mask].astype(np.float64) - predictions[mask]
            squared_error += float(np.square(errors).sum())
            elements += errors.size
    metrics = accumulator.result()
    metrics["mse"] = squared_error / elements
    return metrics


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def boosting_parameters(args, metric="None"):
    return dict(
        objective="regression", metric=metric, device_type="cpu",
        learning_rate=args.learning_rate, num_leaves=args.num_leaves,
        min_data_in_leaf=args.min_data_in_leaf, lambda_l2=1.0,
        max_bin=63, bin_construct_sample_cnt=100_000, histogram_pool_size=128,
        force_col_wise=True, deterministic=True, num_threads=args.threads,
        seed=args.seed, verbosity=-1,
    )


def train_stages(args, params, feature_columns, valid_x, valid_y, sampler, *,
                 label_transform=labels_and_weights, feval=wp_metric,
                 metric_name="valid_sample_wp", higher_is_better=True, valid_weights=None,
                 baseline_scores=None, target_fevals=None,
                 selection_metric=None, log_weighted_mse=False):
    """Shared staged boosting; sampler(stage) supplies training-only rows.

    Each target continues its last booster across stages, while the on-disk
    checkpoint and patience track the global best on the fixed tuning sample.
    With valid_weights, sampler returns (features, labels, weights, manifest).
    Explicit weights apply to both fitting and tuning; label_transform still
    controls training labels (use raw_mse for already-formed residuals).
    Optional baseline scores represent iteration zero (no fitted correction).
    Callers must handle best_iteration=0 without loading a model file.
    target_fevals optionally supplies a separate evaluation callable per target.
    log_weighted_mse records built-in weighted l2 on the current training sample
    and fixed tuning sample. Custom evaluation runs only on the tuning dataset.
    """
    states = [dict(best_score=None, best_iteration=0, stale_rounds=0, stopped=False)
              for _ in TARGET_COLUMNS]
    if baseline_scores is not None:
        if len(baseline_scores) != len(states) or not np.isfinite(baseline_scores).all():
            raise ValueError("Expected one finite baseline score per target")
        for state, score in zip(states, baseline_scores):
            state["best_score"] = float(score)
    boosters = [None, None]
    with (args.output / "history.csv").open("w", newline="") as stream:
        fields = ["target", "stage", "iteration", metric_name]
        if log_weighted_mse:
            fields += ["training_weighted_mse", "validation_tuning_weighted_mse"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        if baseline_scores is not None:
            for side, (target, score) in enumerate(zip(TARGET_COLUMNS, baseline_scores)):
                row = dict(target=target, stage=0, iteration=0, **{metric_name: score})
                if log_weighted_mse:
                    row["validation_tuning_weighted_mse"] = float(np.average(
                        np.square(valid_y[:, side].astype(np.float64)), weights=valid_weights[:, side]))
                writer.writerow(row)
            stream.flush()
        for stage in range(1, args.stages + 1):
            if valid_weights is None:
                train_x, train_y, sample = sampler(stage)
                train_weights = None
            else:
                train_x, train_y, train_weights, sample = sampler(stage)
            write_json(args.output / f"sample_stage_{stage:03d}.json", sample)
            print(f"Stage {stage}/{args.stages}: {len(train_x):,} training rows", flush=True)
            for side, target in enumerate(TARGET_COLUMNS):
                if states[side]["stopped"]:
                    continue
                labels, weights = label_transform(train_y[:, side], args.loss)
                tuning_weights = None
                if train_weights is not None:
                    weights = train_weights[:, side].copy()
                    tuning_weights = valid_weights[:, side].copy()
                    for values in (weights, tuning_weights):
                        if not np.isfinite(values).all() or np.any(values < 0) or not np.any(values > 0):
                            raise ValueError(f"{target}: sample weights must be finite, nonnegative, and have positive total")
                train_data = lgb.Dataset(train_x, label=labels, weight=weights,
                                         feature_name=feature_columns, free_raw_data=True)
                valid_data = lgb.Dataset(valid_x, label=valid_y[:, side].copy(),
                                         weight=tuning_weights, reference=train_data, free_raw_data=True)
                current_feval = feval if target_fevals is None else target_fevals[side]

                def tuning_feval(predictions, dataset):
                    return current_feval(predictions, dataset) if dataset is valid_data else []

                booster = lgb.train(
                    params, train_data, num_boost_round=args.rounds_per_stage,
                    valid_sets=[train_data, valid_data] if log_weighted_mse else [valid_data],
                    valid_names=["training_sample", "fixed_tuning_sample"] if log_weighted_mse else ["fixed_tuning_sample"],
                    feval=tuning_feval if current_feval is not None else None,
                    init_model=boosters[side], keep_training_booster=True,
                    callbacks=[lgb.log_evaluation(0 if args.no_progress or log_weighted_mse else 25),
                               checkpoint_callback(
                                   states[side], target, stage, args, writer, stream,
                                   metric_name=metric_name, higher_is_better=higher_is_better,
                                   selection_metric=selection_metric, log_weighted_mse=log_weighted_mse)],
                )
                booster.free_dataset()
                boosters[side] = booster
                del booster, train_data, valid_data, labels, weights
                gc.collect()
                print(f"{target}: best {metric_name} {states[side]['best_score']:.6f} "
                      f"at tree {states[side]['best_iteration']}", flush=True)
            del train_x, train_y, train_weights
            gc.collect()
            if all(state["stopped"] for state in states):
                break
    return states, stage


def fit(args):
    memory_limit = limit_memory()
    if args.train.resolve() == args.validation.resolve() or args.train.samefile(args.validation):
        raise ValueError("Training and validation must use different files")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new --output")
    progress = not args.no_progress
    train_counts = eligible_counts(args.train, False, progress)
    valid_counts = eligible_counts(args.validation, True, progress)
    valid_x, valid_y, valid_sample = sample_rows(
        args.validation, valid_counts, args.valid_rows, args.seed, True, progress)
    args.output.mkdir(parents=True, exist_ok=True)
    params = boosting_parameters(args)
    config = {key: str(value) if isinstance(value, Path) else value
              for key, value in vars(args).items()}
    config.update(model="lightgbm", features=MODEL_FEATURE_COLUMNS,
                  raw_features=FEATURE_COLUMNS, targets=list(TARGET_COLUMNS),
                  feature_engineering=dict(ewma_features=list(EWMA_FEATURES),
                                           ewma_spans=list(EWMA_SPANS),
                                           values="signed x_t - EWMA_t; current row included",
                                           initialization="first row; reset per sequence"),
                  memory_limit_bytes=memory_limit, lightgbm_version=lgb.__version__,
                  numpy_version=np.__version__, parameters=params,
                  sampling="random sequence subset per stage; balanced random rows per sequence; stages may overlap",
                  validation_sample=valid_sample)
    write_json(args.output / "config.json", config)

    def sampler(stage):
        return sample_rows(args.train, train_counts, args.train_rows,
                           args.seed + stage, False, progress,
                           sequence_limit=args.sequences_per_stage)

    states, stage = train_stages(args, params, MODEL_FEATURE_COLUMNS,
                                 valid_x, valid_y, sampler)
    # Only best checkpoints are used for final metrics, never the final stage's trees.
    del valid_x, valid_y
    gc.collect()
    model = LightGBMRegressor.load(args.output)
    metrics = evaluate(model, args.validation, args.threads, progress)
    report = dict(metrics=metrics, targets=dict(zip(TARGET_COLUMNS, states)),
                  completed_stages=stage, memory_limit_bytes=memory_limit,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    write_json(args.output / "evaluation.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument("--validation", type=Path, default=Path("datasets/valid.parquet"))
    parser.add_argument("--output", type=Path, default=Path("models/runs/lightgbm"))
    training_size = parser.add_mutually_exclusive_group()
    training_size.add_argument("--train-rows", type=positive_int,
                               help="row budget per stage, balanced across selected sequences (default/max: 2000000)")
    training_size.add_argument("--train-sequences", type=positive_int,
                               help="legacy row-budget alias: N * 19901 rows; use --sequences-per-stage for sequence count")
    parser.add_argument("--sequences-per-stage", type=positive_int, default=DEFAULT_SEQUENCES_PER_STAGE,
                        help="random training sequences per stage (default: 500)")
    parser.add_argument("--valid-rows", type=positive_int, default=MAX_VALID_ROWS)
    parser.add_argument("--stages", type=positive_int, default=10)
    parser.add_argument("--rounds-per-stage", type=positive_int, default=100)
    parser.add_argument("--patience", type=positive_int, default=100,
                        help="non-improving boosting rounds across stages, separately per target")
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=positive_int, default=31)
    parser.add_argument("--min-data-in-leaf", type=positive_int, default=100)
    parser.add_argument("--loss", choices=["raw_mse", "clipped_mse", "weighted_clipped_mse"],
                        default="weighted_clipped_mse")
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if args.train_rows is None:
        args.train_rows = (args.train_sequences * (SEQUENCE_LENGTH - WARMUP)
                           if args.train_sequences is not None else MAX_TRAIN_ROWS)
    if args.train_rows > MAX_TRAIN_ROWS or args.valid_rows > MAX_VALID_ROWS:
        parser.error("Memory budget requires --train-rows <= 2000000 and --valid-rows <= 250000")
    if args.threads > 8:
        parser.error("Memory budget requires --threads <= 8")
    if not 2 <= args.num_leaves <= 255:
        parser.error("--num-leaves must be between 2 and 255")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not math.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("--min-delta must be finite and nonnegative")
    try:
        fit(args)
    except MemoryError:
        parser.exit(1, "Memory limit reached; reduce --train-rows, --valid-rows or --num-leaves.\n")


if __name__ == "__main__":
    main()
