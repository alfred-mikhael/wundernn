r"""Analyze large, shared validation failures across trained sequence models.

Run from the starterpack root:
    python -m scripts.error_analysis --failure-analysis \
        --gru-checkpoint experiments/gru_ema_std/best.pt \
        --tcn-checkpoint experiments/tcn_large_resumed/best.pt \
        --mlp-checkpoint experiments/mlp_ema/best.pt \
        --output analysis/failures
    python -m scripts.error_analysis --summarize-failures \
        --output analysis/failures

The analysis evaluates every validation sequence without fitting a correction
model. It saves scored predictions and causal input diagnostics, global scores,
sequence metrics, error overlaps, target/position/input cohorts, and plots.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from models.cli.arguments import positive_int
from models.engine import run_epoch
from models.feature_engineering import calibrate_adaptive_ema
from models.utils import load_model
from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    METRIC_CLIP,
    GlobalAccumulator,
    weighted_pearson,
)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def prediction_head(model):
    """Find the final linear projection in the supported regression models."""
    for name in ("head", "head2", "readout"):
        head = getattr(model, name, None)
        if isinstance(head, torch.nn.Sequential):
            head = head[-1]
        if isinstance(head, torch.nn.Linear):
            return head
    raise ValueError(f"Cannot locate prediction head for {type(model).__name__}")


class SequencePredictor:
    """Capture per-step head inputs without changing either model's forward API."""

    def __init__(self, model, device, chunk_size):
        self.model = model.to(device).eval()
        self.head = prediction_head(model)
        self.device = torch.device(device)
        self.chunk_size = chunk_size
        self.feature_columns = FEATURE_COLUMNS + [
            f"hidden_{index}" for index in range(self.head.in_features)
        ]

    def __call__(self, raw):
        """Infer [steps, features] or [batch, steps, features], preserving shape."""
        single = raw.ndim == 2
        if single:
            raw = raw[None]
        if (
            raw.ndim != 3
            or raw.shape[-1] != len(FEATURE_COLUMNS)
            or not all(raw.shape[:2])
        ):
            raise ValueError(
                "Expected nonempty [batch, steps, features] or [steps, features]"
            )
        shape = raw.shape[:2]
        predictions = np.empty((*shape, len(TARGET_COLUMNS)), dtype=np.float32)
        hidden_vectors = np.empty((*shape, self.head.in_features), dtype=np.float32)
        captured = []

        def capture(_module, inputs):
            captured.append(inputs[0].detach())

        handle = self.head.register_forward_pre_hook(capture)
        state = None
        try:
            with torch.inference_mode():
                for start in range(0, raw.shape[1], self.chunk_size):
                    end = min(start + self.chunk_size, raw.shape[1])
                    inputs = torch.as_tensor(
                        raw[:, start:end], dtype=torch.float32, device=self.device
                    )
                    output, state = self.model(inputs, state)
                    if len(captured) != 1:
                        raise ValueError("Expected one prediction-head call per chunk")
                    predictions[:, start:end] = output.cpu().numpy()
                    hidden_vectors[:, start:end] = captured.pop().cpu().numpy()
        finally:
            handle.remove()
        if not np.isfinite(predictions).all() or not np.isfinite(hidden_vectors).all():
            raise FloatingPointError(
                "Nonfinite checkpoint predictions or hidden vectors"
            )
        return (
            (predictions[0], hidden_vectors[0])
            if single
            else (predictions, hidden_vectors)
        )

    def residual_features(self, raw, targets):
        predictions, hidden = self(raw)
        return (
            np.concatenate((raw, hidden), axis=-1),
            np.clip(targets, -METRIC_CLIP, METRIC_CLIP) - predictions,
        )

    def cache_identity(self):
        digest = hashlib.sha256()
        for name, tensor in sorted(self.model.state_dict().items()):
            value = tensor.detach().cpu().contiguous().numpy()
            digest.update(name.encode())
            digest.update(str((value.dtype, value.shape)).encode())
            digest.update(value.tobytes())
        return dict(
            model=type(self.model).__qualname__, weights_sha256=digest.hexdigest()
        )


def load_predictor(path, architecture, device, chunk_size):
    loaded = load_model(path, device=device, expected_model=architecture)
    checkpoint, config, model = loaded.checkpoint, loaded.config, loaded.model
    return SequencePredictor(model, device, chunk_size), {
        "path": str(path.resolve()),
        "epoch": checkpoint["epoch"],
        "architecture": architecture,
        "checkpoint_metrics": checkpoint.get("metrics"),
    }


class Scores:
    def __init__(self):
        self.wp = GlobalAccumulator()
        self.squared = np.zeros(2)
        self.absolute = np.zeros(2)
        self.residual = np.zeros(2)

    def add(self, targets, predictions, mask):
        self.wp.add(targets, predictions, mask)
        residual = targets[mask].astype(np.float64) - predictions[mask]
        self.squared += np.square(residual).sum(axis=0)
        self.absolute += np.abs(residual).sum(axis=0)
        self.residual += residual.sum(axis=0)

    def result(self):
        count = self.wp.selected_rows
        wp = (
            self.wp.result() if count else dict(t0=None, t1=None, weighted_pearson=None)
        )
        result = dict(
            rows=count,
            mse=float(self.squared.sum() / (2 * count)) if count else None,
            weighted_pearson=wp["weighted_pearson"],
        )
        for side, target in enumerate(TARGET_COLUMNS):
            for name, values in (
                ("mse", self.squared),
                ("mae", self.absolute),
                ("bias", self.residual),
            ):
                result[f"{target}_{name}"] = (
                    float(values[side] / count) if count else None
                )
            result[f"{target}_wp"] = wp[target]
        return result


def sequence_scores(targets, predictions, mask):
    scores = Scores()
    scores.add(targets, predictions, mask)
    return scores.result()


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_interval(values, seed, replicates):
    """CI for an equally weighted mean of paired sequence differences."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        return dict(sequences=0, mean=None, ci95=None)
    result = dict(sequences=len(values), mean=float(values.mean()), ci95=None)
    if len(values) > 1:
        rng = np.random.default_rng(seed)
        means = [
            rng.choice(values, len(values), replace=True).mean()
            for _ in range(replicates)
        ]
        result["ci95"] = np.quantile(means, [0.025, 0.975]).tolist()
    return result


class AnalysisModel(torch.nn.Module):
    """Adapt one or more checkpoints to run_epoch while retaining head inputs."""

    def __init__(self, predictors, *, capture_vectors=True):
        super().__init__()
        self.models = torch.nn.ModuleDict(
            {name: predictor.model for name, predictor in predictors.items()}
        )
        self.outputs, self.vectors, self.offset = {}, {}, 0
        self.capture_vectors = capture_vectors

    def forward(self, inputs, states=None):
        states = [None] * len(self.models) if states is None else states
        end = self.offset + inputs.shape[1]
        next_states, first_output = [], None
        for (name, model), state in zip(self.models.items(), states):
            captured = []
            head = prediction_head(model)
            handle = (
                head.register_forward_pre_hook(
                    lambda _module, args: captured.append(args[0].detach())
                )
                if self.capture_vectors
                else None
            )
            try:
                output, state = model(inputs, state)
            finally:
                if handle is not None:
                    handle.remove()
            if self.capture_vectors and len(captured) != 1:
                raise ValueError("Expected one prediction-head call per chunk")
            if self.offset == 0:
                self.outputs[name] = np.empty(
                    (len(inputs), SEQUENCE_LENGTH, len(TARGET_COLUMNS)),
                    dtype=np.float32,
                )
                if self.capture_vectors:
                    self.vectors[name] = np.empty(
                        (len(inputs), SEQUENCE_LENGTH, head.in_features),
                        dtype=np.float32,
                    )
            self.outputs[name][:, self.offset : end] = output.detach().cpu().numpy()
            if self.capture_vectors:
                self.vectors[name][:, self.offset : end] = captured[0].cpu().numpy()
            next_states.append(state)
            if first_output is None:
                first_output = output
        self.offset = end
        return first_output, next_states

    def take_batch(self):
        if self.offset != SEQUENCE_LENGTH:
            raise ValueError(
                "Expected complete sequences before consuming inference results"
            )
        outputs, vectors = self.outputs, self.vectors
        self.outputs, self.vectors, self.offset = {}, {}, 0
        if not all(
            np.isfinite(array).all() for array in [*outputs.values(), *vectors.values()]
        ):
            raise FloatingPointError("Nonfinite predictions or hidden vectors")
        return outputs, vectors


def run_inference(
    predictors,
    path,
    args,
    validation,
    on_batch,
    description,
    *,
    groups=None,
    capture_vectors=True,
):
    """Use the shared batched, prefetched epoch runner for all analysis inference."""
    model = AnalysisModel(predictors, capture_vectors=capture_vectors)
    device = next(iter(predictors.values())).device
    # A separate reader for IDs avoids sharing the prefetch loader's reader.
    with pq.ParquetFile(path) as parquet, pq.ParquetFile(
        path
    ) as metadata, torch.inference_mode():

        def consume(groups, raw, targets, masks, _predictions):
            outputs, hidden = model.take_batch()
            ids = [
                int(
                    metadata.read_row_group(int(group), columns=["seq_ix"])["seq_ix"][
                        0
                    ].as_py()
                )
                for group in groups
            ]
            on_batch(groups, ids, raw, targets, masks, outputs, hidden)

        selected_groups = (
            list(range(parquet.num_row_groups)) if groups is None else groups
        )
        return run_epoch(
            model,
            parquet,
            selected_groups,
            batch_size=args.inference_batch_size,
            chunk_size=args.chunk_size,
            device=device,
            progress=not args.no_progress,
            validation=validation,
            on_batch=consume,
            description=description,
        )


def input_conditions(raw, calibration):
    """Causal diagnostics; scale features using a fixed training-only sample."""
    z = (raw - np.asarray(calibration["raw_mean"], np.float32)) / np.asarray(
        calibration["raw_scale"], np.float32
    )
    changes = np.diff(z, axis=0, prepend=z[:1])
    energy = np.square(changes).mean(axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(energy, dtype=np.float64)))
    ends = np.arange(1, len(raw) + 1)
    starts = np.maximum(0, ends - 64)
    conditions = dict(
        input_magnitude=np.sqrt(np.square(z).mean(axis=1)),
        input_jump=np.sqrt(energy),
        recent_volatility64=np.sqrt(
            (cumulative[ends] - cumulative[starts]) / (ends - starts)
        ),
        update_fraction=np.mean(changes != 0, axis=1),
        i0_price_jump=np.sqrt(np.square(changes[:, :22]).mean(axis=1)),
        i1_price_jump=np.sqrt(np.square(changes[:, 52:74]).mean(axis=1)),
        i0_volume_magnitude=np.sqrt(np.square(z[:, 22:44]).mean(axis=1)),
        i1_volume_magnitude=np.sqrt(np.square(z[:, 74:96]).mean(axis=1)),
        auxiliary_magnitude=np.sqrt(np.square(z[:, 104:]).mean(axis=1)),
    )
    conditions.update(
        {
            name: raw[:, index]
            for index, name in enumerate(FEATURE_COLUMNS)
            if name.startswith("a")
        }
    )
    return {name: values.astype(np.float32) for name, values in conditions.items()}


def failure_cache_table(group, sequence_id, targets, outputs, mask, conditions):
    """Store only scored rows, with identifiers for reproducible sequence plots."""
    count = int(mask.sum())
    columns = dict(
        row_group=np.full(count, group, np.int32),
        seq_ix=np.full(count, sequence_id, np.int64),
        step_in_seq=np.flatnonzero(mask).astype(np.int32),
    )
    columns.update(
        {target: targets[mask, side] for side, target in enumerate(TARGET_COLUMNS)}
    )
    columns.update(
        {
            f"{name}_{target}": values[mask, side]
            for name, values in outputs.items()
            for side, target in enumerate(TARGET_COLUMNS)
        }
    )
    columns.update({name: values[mask] for name, values in conditions.items()})
    return pa.table(columns)


def collect_failure_predictions(predictors, args, calibration):
    """Compare all validation sequences without fitting or combining models."""
    totals = {name: Scores() for name in predictors}
    sequence_rows, writer = [], None

    def consume(groups, ids, raw, targets, masks, predictions, _vectors):
        nonlocal writer
        for index, (group, sequence_id, mask) in enumerate(zip(groups, ids, masks)):
            if not mask.any():
                continue
            outputs = {name: values[index] for name, values in predictions.items()}
            row = dict(row_group=group, seq_ix=sequence_id, rows=int(mask.sum()))
            for name, values in outputs.items():
                totals[name].add(targets[index], values, mask)
                row.update(
                    {
                        f"{name}_{key}": value
                        for key, value in sequence_scores(
                            targets[index], values, mask
                        ).items()
                        if key != "rows"
                    }
                )
            sequence_rows.append(row)
            table = failure_cache_table(
                group,
                sequence_id,
                targets[index],
                outputs,
                mask,
                input_conditions(raw[index], calibration),
            )
            if writer is None:
                writer = pq.ParquetWriter(
                    args.output / "predictions.parquet",
                    table.schema,
                    compression="zstd",
                )
            writer.write_table(table)
        print(
            f"Compared {groups[-1] + 1} validation sequences; {sum(row['rows'] for row in sequence_rows):,} scored rows",
            flush=True,
        )

    try:
        run_inference(
            predictors,
            args.validation,
            args,
            True,
            consume,
            "Failure comparison",
            capture_vectors=False,
        )
    finally:
        if writer is not None:
            writer.close()
    if not sequence_rows:
        raise ValueError("Validation contains no scored rows")
    write_csv(args.output / "sequence_metrics.csv", sequence_rows)
    return {name: value.result() for name, value in totals.items()}


def run_failure_analysis(predictors, checkpoints, args, config):
    """Full-validation diagnostics, independent of residual-training splits."""
    if args.train.samefile(args.validation):
        raise ValueError("Diagnostic feature scaling requires a separate training file")
    calibration = calibrate_adaptive_ema(args.train, seed=args.seed)
    config.update(
        diagnostic_scaling=calibration,
        validation_split="all sequences; no residual fitting",
    )
    write_json(args.output / "config.json", config)
    metrics = collect_failure_predictions(predictors, args, calibration)
    report = dict(metrics=metrics, checkpoints=checkpoints)
    write_json(args.output / "report.json", report)
    report = summarize_failure_cache(args.output, args.seed, args.bootstrap_replicates)
    print(
        json.dumps(
            {key: report[key] for key in ("metrics", "failures")},
            indent=2,
            allow_nan=False,
        )
    )


def failure_arrays(frame, names, target):
    """Use the metric's clipping for local error diagnostics."""
    truth = np.clip(frame[target], -METRIC_CLIP, METRIC_CLIP)
    predictions = np.column_stack(
        [
            np.clip(frame[f"{name}_{target}"], -METRIC_CLIP, METRIC_CLIP)
            for name in names
        ]
    )
    return truth, predictions, predictions - truth[:, None]


def diagnostic_ratio(numerator, denominator):
    """Represent undefined rates as JSON null rather than zero or NaN."""
    return float(numerator / denominator) if denominator else None


def diagnostic_mean(values):
    return diagnostic_ratio(values.sum(dtype=np.float64), values.size)


def diagnostic_correlation(left, right):
    if np.std(left, dtype=np.float64) == 0 or np.std(right, dtype=np.float64) == 0:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def failure_overlap(frame, names):
    """Separate shared residuals, large misses, wrong signs, and tail overlap."""
    pairs, targets = [], {}
    for target in TARGET_COLUMNS:
        truth, predictions, errors = failure_arrays(frame, names, target)
        absolute = np.abs(errors)
        failed = absolute >= 1.0
        large = np.abs(truth) >= 1.0
        wrong = predictions * truth[:, None] < 0
        shared = failed.all(axis=1)
        weighted_errors = np.abs(truth[:, None]) * errors**2
        cutoffs = np.quantile(absolute, 0.9, axis=0)
        tails = absolute >= cutoffs
        targets[target] = dict(
            rows=len(truth),
            all_models_fail_rate=float(shared.mean()),
            any_model_fails_rate=float(failed.any(axis=1).mean()),
            independent_all_fail_rate=float(failed.mean(axis=0).prod()),
            shared_failure_weighted_error_share=diagnostic_ratio(
                weighted_errors[shared].sum(), weighted_errors.sum()
            ),
            all_wrong_sign_large_target_rate=diagnostic_mean(wrong[large].all(axis=1)),
            all_fail_given_prediction_spread_below_025=diagnostic_mean(
                shared[np.ptp(predictions, axis=1) < 0.25]
            ),
            models={
                name: dict(
                    fail_rate=float(failed[:, index].mean()),
                    fraction_of_failures_shared_by_all=diagnostic_ratio(
                        shared.sum(), failed[:, index].sum()
                    ),
                    clipped_mse=float(np.square(errors[:, index]).mean()),
                    weighted_clipped_mse=diagnostic_ratio(
                        weighted_errors[:, index].sum(), np.abs(truth).sum()
                    ),
                    wrong_sign_large_target_rate=diagnostic_mean(wrong[large, index]),
                    top_decile_absolute_error_threshold=float(cutoffs[index]),
                )
                for index, name in enumerate(names)
            },
        )
        for left, right in combinations(range(len(names)), 2):
            correlations = dict(
                prediction_correlation=diagnostic_correlation(
                    predictions[:, left], predictions[:, right]
                ),
                clipped_residual_correlation=diagnostic_correlation(
                    errors[:, left], errors[:, right]
                ),
                squared_error_correlation=diagnostic_correlation(
                    errors[:, left] ** 2, errors[:, right] ** 2
                ),
            )
            for threshold in (0.5, 1.0, 1.5):
                a, b = absolute[:, left] >= threshold, absolute[:, right] >= threshold
                both = a & b
                pairs.append(
                    dict(
                        target=target,
                        model_a=names[left],
                        model_b=names[right],
                        threshold=threshold,
                        **correlations,
                        fail_a=float(a.mean()),
                        fail_b=float(b.mean()),
                        both_fail=float(both.mean()),
                        b_fails_given_a=diagnostic_ratio(both.sum(), a.sum()),
                        a_fails_given_b=diagnostic_ratio(both.sum(), b.sum()),
                        jaccard=diagnostic_ratio(both.sum(), (a | b).sum()),
                        b_top_decile_given_a=diagnostic_ratio(
                            (tails[:, left] & tails[:, right]).sum(),
                            tails[:, left].sum(),
                        ),
                    )
                )
    return targets, pairs


def cohort_failure_metrics(truth, predictions, selected, names):
    """Describe a cohort without treating squared error as the official metric."""
    y, p = truth[selected], predictions[selected]
    if not len(y):
        return {}
    errors = p - y[:, None]
    failed = np.abs(errors) >= 1.0
    result = dict(
        rows=len(y),
        all_fail_rate=float(failed.all(axis=1).mean()),
        mean_absolute_target=float(np.abs(y).mean()),
        large_target_fraction=float((np.abs(y) >= 1.0).mean()),
    )
    for index, name in enumerate(names):
        result.update(
            {
                f"{name}_fail_rate": float(failed[:, index].mean()),
                f"{name}_wp": weighted_pearson(y, p[:, index]),
                f"{name}_clipped_mse": float(np.square(errors[:, index]).mean()),
                f"{name}_mean_prediction_aligned_with_truth": float(
                    (p[:, index] * np.sign(y)).mean()
                ),
            }
        )
    return result


def target_and_position_cohorts(frame, names):
    """Distinguish target tails from within-sequence warm-up or drift effects."""
    target_rows, position_rows = [], []
    steps = frame["step_in_seq"]
    for target in TARGET_COLUMNS:
        truth, predictions, _ = failure_arrays(frame, names, target)
        magnitude = np.abs(frame[target])
        edges = [0, 0.25, 0.5, 1, 1.5, 2, np.inf]
        for low, high in zip(edges, edges[1:]):
            selected = (magnitude >= low) & (magnitude < high)
            metrics = cohort_failure_metrics(truth, predictions, selected, names)
            if metrics:
                target_rows.append(
                    dict(target=target, lower=low, upper=str(high), **metrics)
                )
        edges = [99, 500, 1000, 2000, 5000, 10000, 15000, 20000]
        for low, high in zip(edges, edges[1:]):
            metrics = cohort_failure_metrics(
                truth, predictions, (steps >= low) & (steps < high), names
            )
            if metrics:
                position_rows.append(
                    dict(
                        target=target,
                        start_step=low,
                        end_step_exclusive=high,
                        **metrics,
                    )
                )
    return target_rows, position_rows


def bootstrap_rate_difference(groups, selected, bins, shared, replicates, seed):
    """High-minus-low failure rate CI, resampling whole confirmation sequences."""
    ids, inverse = np.unique(groups[selected], return_inverse=True)
    if len(ids) < 2:
        return dict(difference=None, ci95=None)
    bucket, failures = bins[selected], shared[selected]
    counts = np.column_stack(
        [
            np.bincount(inverse, weights=bucket == value, minlength=len(ids))
            for value in (0, bins.max())
        ]
    )
    misses = np.column_stack(
        [
            np.bincount(
                inverse, weights=(bucket == value) & failures, minlength=len(ids)
            )
            for value in (0, bins.max())
        ]
    )
    if not np.all(counts.sum(axis=0)):
        return dict(difference=None, ci95=None)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(replicates):
        sample = rng.integers(len(ids), size=len(ids))
        total = counts[sample].sum(axis=0)
        if np.all(total):
            rates = misses[sample].sum(axis=0) / total
            estimates.append(rates[1] - rates[0])
    rates = misses.sum(axis=0) / counts.sum(axis=0)
    return dict(
        difference=float(rates[1] - rates[0]),
        ci95=np.quantile(estimates, [0.025, 0.975]).tolist(),
    )


def condition_failure_cohorts(frame, names, seed, replicates):
    """Set input bins on one sequence half; check associations on the other."""
    groups = frame["row_group"]
    unique = np.unique(groups)
    shuffled = np.random.default_rng(seed).permutation(unique)
    discovery_groups = shuffled[: len(shuffled) // 2]
    discovery = np.isin(groups, discovery_groups)
    excluded = {"row_group", "seq_ix", "step_in_seq", *TARGET_COLUMNS}
    excluded.update(f"{name}_{target}" for name in names for target in TARGET_COLUMNS)
    conditions = [name for name in frame if name not in excluded]
    rows, contrasts, cutpoints = [], [], {}
    for condition in conditions:
        values = frame[condition]
        cuts = np.unique(np.quantile(values[discovery], [0.25, 0.5, 0.75]))
        bins = np.searchsorted(cuts, values, side="left")
        cutpoints[condition] = cuts.tolist()
        for target in TARGET_COLUMNS:
            truth, predictions, errors = failure_arrays(frame, names, target)
            shared = (np.abs(errors) >= 1).all(axis=1)
            for partition, eligible in (
                ("all", np.ones(len(groups), bool)),
                ("confirmation", ~discovery),
            ):
                for bucket in np.unique(bins):
                    selected = eligible & (bins == bucket)
                    metrics = cohort_failure_metrics(
                        truth, predictions, selected, names
                    )
                    if metrics:
                        rows.append(
                            dict(
                                condition=condition,
                                target=target,
                                partition=partition,
                                bin=int(bucket),
                                **metrics,
                            )
                        )
            for population, selected in (
                ("all_targets", ~discovery),
                ("abs_target_ge_1", ~discovery & (np.abs(truth) >= 1)),
            ):
                interval = bootstrap_rate_difference(
                    groups, selected, bins, shared, replicates, seed
                )
                contrasts.append(
                    dict(
                        condition=condition,
                        target=target,
                        population=population,
                        high_minus_low=interval["difference"],
                        ci95=interval["ci95"],
                    )
                )
    return (
        rows,
        contrasts,
        dict(
            discovery_groups=sorted(discovery_groups.tolist()),
            confirmation_groups=sorted(shuffled[len(shuffled) // 2 :].tolist()),
            cutpoints=cutpoints,
        ),
    )


def sequence_failure_summary(frame, names):
    """Rank sequences by shared failure rate and metric-aligned squared error."""
    groups, first, inverse = np.unique(
        frame["row_group"], return_index=True, return_inverse=True
    )
    counts = np.bincount(inverse)
    rows = [
        dict(row_group=int(group), seq_ix=int(frame["seq_ix"][index]), rows=int(count))
        for group, index, count in zip(groups, first, counts)
    ]
    for target in TARGET_COLUMNS:
        truth, predictions, errors = failure_arrays(frame, names, target)
        shared = (np.abs(errors) >= 1).all(axis=1)
        rates = np.bincount(inverse, weights=shared) / counts
        total_weight = np.bincount(inverse, weights=np.abs(truth))
        weighted_error = np.abs(truth) * np.square(errors).mean(axis=1)
        losses = np.bincount(inverse, weights=weighted_error) / np.maximum(
            total_weight, 1e-12
        )
        for index, row in enumerate(rows):
            row[f"{target}_all_fail_rate"] = float(rates[index])
            row[f"{target}_mean_weighted_clipped_mse"] = float(losses[index])
    for row in rows:
        row["mean_all_fail_rate"] = float(
            np.mean([row[f"{target}_all_fail_rate"] for target in TARGET_COLUMNS])
        )
    return sorted(rows, key=lambda row: -row["mean_all_fail_rate"])


def sequence_score_comparison(output, names):
    """Compare sequence difficulty; these averages are not global WP scores."""
    with (output / "sequence_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    scores = np.array(
        [[float(row[f"{name}_weighted_pearson"]) for name in names] for row in rows]
    )
    count = math.ceil(0.1 * len(rows))
    worst = [set(np.argsort(scores[:, index])[:count]) for index in range(len(names))]
    pairs = [
        dict(
            model_a=names[left],
            model_b=names[right],
            sequence_wp_correlation=diagnostic_correlation(
                scores[:, left], scores[:, right]
            ),
            worst_decile_overlap=len(worst[left] & worst[right]),
            worst_decile_count=count,
        )
        for left, right in combinations(range(len(names)), 2)
    ]
    return dict(sequences=len(rows), pairs=pairs)


def within_sequence_failure_difference(groups, low, high, shared, seed, replicates):
    """Pair extremes within sequences with at least 20 scored rows in each."""
    _, inverse = np.unique(groups, return_inverse=True)
    low_count = np.bincount(inverse, weights=low)
    high_count = np.bincount(inverse, weights=high)
    low_failed = np.bincount(inverse, weights=low & shared)
    high_failed = np.bincount(inverse, weights=high & shared)
    eligible = (low_count >= 20) & (high_count >= 20)
    differences = (
        high_failed[eligible] / high_count[eligible]
        - low_failed[eligible] / low_count[eligible]
    )
    return paired_interval(differences, seed, replicates)


def matched_condition_checks(frame, names, split, seed, replicates):
    """Explore target-size and sequence composition for selected input effects."""
    confirmation = np.isin(frame["row_group"], split["confirmation_groups"])
    bands, within = [], []
    edges = [0, 0.25, 0.5, 1, 1.5, 2, np.inf]
    for condition in ("a6", "input_magnitude", "recent_volatility64"):
        cuts = split["cutpoints"][condition]
        low = confirmation & (frame[condition] <= cuts[0])
        high = confirmation & (frame[condition] > cuts[-1])
        for target in TARGET_COLUMNS:
            truth, predictions, errors = failure_arrays(frame, names, target)
            shared = (np.abs(errors) >= 1).all(axis=1)
            magnitude = np.abs(frame[target])
            for lower, upper in zip(edges, edges[1:]):
                band = (magnitude >= lower) & (magnitude < upper)
                a, b = low & band, high & band
                bands.append(
                    dict(
                        condition=condition,
                        target=target,
                        lower=lower,
                        upper=str(upper),
                        low_rows=int(a.sum()),
                        high_rows=int(b.sum()),
                        low_all_fail_rate=diagnostic_mean(shared[a]),
                        high_all_fail_rate=diagnostic_mean(shared[b]),
                    )
                )
            interval = within_sequence_failure_difference(
                frame["row_group"], low, high, shared, seed, replicates
            )
            within.append(dict(condition=condition, target=target, **interval))
    return bands, within


def plot_failure_summary(output, names, overlaps, conditions, positions):
    """Visualize co-failures and input volatility without an ensemble."""
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), squeeze=False)
    colors = dict(gru="#3975bb", tcn="#d87828", mlp="#38875b")
    for side, target in enumerate(TARGET_COLUMNS):
        matrix = np.eye(len(names))
        for row in overlaps:
            if row["target"] == target and row["threshold"] == 1.0:
                a, b = names.index(row["model_a"]), names.index(row["model_b"])
                matrix[a, b], matrix[b, a] = (
                    row["b_fails_given_a"],
                    row["a_fails_given_b"],
                )
        axis = axes[side, 0]
        axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for (a, b), value in np.ndenumerate(matrix):
            label = f"{value:.0%}" if np.isfinite(value) else "n/a"
            axis.text(
                b,
                a,
                label,
                ha="center",
                va="center",
                color="white" if value > 0.65 else "black",
            )
        axis.set(
            xticks=range(len(names)),
            xticklabels=names,
            yticks=range(len(names)),
            yticklabels=names,
            title=f"{target}: P(column fails | row fails)",
            xlabel="Other model",
            ylabel="Failing model",
        )
        rows = [
            r
            for r in conditions
            if r["target"] == target
            and r["condition"] == "recent_volatility64"
            and r["partition"] == "confirmation"
        ]
        axis = axes[side, 1]
        for name in names:
            axis.plot(
                [r["bin"] + 1 for r in rows],
                [r[f"{name}_fail_rate"] for r in rows],
                marker="o",
                label=name.upper(),
                color=colors[name],
            )
        axis.plot(
            [r["bin"] + 1 for r in rows],
            [r["all_fail_rate"] for r in rows],
            "k--",
            label="All models",
        )
        axis.set(
            title=f"{target}: input-change volatility",
            xlabel="Volatility quartile (confirmation sequences)",
            ylabel="Fraction with clipped absolute error ≥ 1",
        )
        axis.legend(fontsize=8)
        rows = [r for r in positions if r["target"] == target]
        axis = axes[side, 2]
        for name in names:
            axis.plot(
                [(r["start_step"] + r["end_step_exclusive"]) / 2 for r in rows],
                [r[f"{name}_wp"] for r in rows],
                marker="o",
                label=name.upper(),
                color=colors[name],
            )
        axis.set(
            title=f"{target}: performance through sequence",
            xlabel="Step in sequence",
            ylabel="Global WP within position bin",
        )
        axis.legend(fontsize=8)
    figure.suptitle(
        "Validation failure comparison — saved best checkpoints", fontsize=16
    )
    figure.tight_layout()
    figure.savefig(output / "failure_summary.png", dpi=160)
    plt.close(figure)


def plot_input_conditions(output, names, rows):
    """Show both the official metric and shared errors for observable conditions."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
    labels = dict(
        a6="Additional input a6",
        input_magnitude="Standardized input magnitude",
        recent_volatility64="Recent input-change volatility (64 rows)",
    )
    colors = dict(gru="#3975bb", tcn="#d87828", mlp="#38875b")
    for column, (condition, label) in enumerate(labels.items()):
        selected = [
            row
            for row in rows
            if row["condition"] == condition and row["partition"] == "confirmation"
        ]
        bins = sorted({row["bin"] for row in selected})
        for name in names:
            wp = [
                np.mean([row[f"{name}_wp"] for row in selected if row["bin"] == bucket])
                for bucket in bins
            ]
            axes[0, column].plot(
                np.array(bins) + 1,
                wp,
                marker="o",
                label=name.upper(),
                color=colors[name],
            )
        failure = [
            np.mean([row["all_fail_rate"] for row in selected if row["bin"] == bucket])
            for bucket in bins
        ]
        axes[1, column].plot(np.array(bins) + 1, failure, marker="o", color="#703d82")
        for side in range(2):
            axes[side, column].set(
                xlabel="Input quartile: low → high", xticks=np.array(bins) + 1
            )
            axes[side, column].grid(alpha=0.2)
        axes[0, column].set(title=label, ylabel="WP averaged across targets")
        axes[1, column].set(ylabel="All-model failure rate, averaged across targets")
        axes[0, column].legend()
    figure.suptitle(
        "Input conditions — checked on 50% of validation sequences", fontsize=15
    )
    figure.tight_layout()
    figure.savefig(output / "input_conditions.png", dpi=160)
    plt.close(figure)


def plot_failure_examples(frame, names, sequence_rows, output):
    """Show scored predictions without joining gaps in the scoring mask."""
    figure, axes = plt.subplots(3, 2, figsize=(16, 10), squeeze=False)
    # Include the worst sequence plus two other high-failure sequences.
    for row_index, row in enumerate(sequence_rows[:3]):
        sequence = {
            key: value[frame["row_group"] == row["row_group"]]
            for key, value in frame.items()
        }
        for side, target in enumerate(TARGET_COLUMNS):
            truth, predictions, errors = failure_arrays(sequence, names, target)
            worst = np.square(errors).min(axis=1).argmax()
            center = int(sequence["step_in_seq"][worst])
            selected = np.abs(sequence["step_in_seq"] - center) <= 200
            axis = axes[row_index, side]
            steps = sequence["step_in_seq"][selected]
            axis.scatter(
                steps,
                truth[selected],
                s=13,
                c="black",
                alpha=0.6,
                label="Clipped truth",
            )
            for index, name in enumerate(names):
                axis.scatter(
                    steps,
                    predictions[selected, index],
                    s=7,
                    alpha=0.65,
                    label=name.upper(),
                )
            axis.set(
                title=f"{target} · sequence {row['seq_ix']} · {row['rows']:,} scored rows total",
                xlabel="Step in sequence (selected shared-error window)",
                ylabel="Clipped value",
                ylim=(-2.15, 2.15),
            )
            axis.legend(fontsize=7, ncol=4)
    figure.tight_layout()
    figure.savefig(output / "failure_examples.png", dpi=160)
    plt.close(figure)


def summarize_failure_cache(output, seed=42, replicates=1000):
    """Rebuild diagnostic reports from scored predictions; no model inference."""
    output = Path(output)
    report = json.loads((output / "report.json").read_text())
    names = list(report["metrics"])
    table = pq.read_table(output / "predictions.parquet")
    frame = {name: table[name].to_numpy() for name in table.column_names}
    del table
    print(f"Summarizing {len(frame['row_group']):,} cached scored rows", flush=True)
    targets, overlaps = failure_overlap(frame, names)
    target_rows, positions = target_and_position_cohorts(frame, names)
    print(
        "Checking input-condition associations across sequence partitions", flush=True
    )
    conditions, contrasts, split = condition_failure_cohorts(
        frame, names, seed, replicates
    )
    bands, within = matched_condition_checks(frame, names, split, seed, replicates)
    sequences = sequence_failure_summary(frame, names)
    for filename, rows in (
        ("failure_overlap.csv", overlaps),
        ("target_magnitude.csv", target_rows),
        ("failure_positions.csv", positions),
        ("failure_conditions.csv", conditions),
        ("sequence_failures.csv", sequences),
    ):
        write_csv(output / filename, rows)
    write_csv(output / "matched_target_conditions.csv", bands)
    plot_failure_summary(output, names, overlaps, conditions, positions)
    plot_input_conditions(output, names, conditions)
    plot_failure_examples(frame, names, sequences, output)
    report.update(
        failure_definition="abs(clip(prediction, -2, 2) - clip(target, -2, 2)) >= 1; separate from official Global WP",
        failures=targets,
        condition_contrasts=contrasts,
        condition_split=split,
        limitations="Observational associations, not causes. Quartile thresholds use discovery sequences and intervals resample confirmation sequences. Checkpoints were already selected on full validation; confirmation is not an untouched test set. Multiple conditions are exploratory, without multiplicity adjustment. Target magnitude is retrospective, unavailable at inference.",
    )
    report["sequence_comparison"] = sequence_score_comparison(output, names)
    report["within_sequence_condition_checks"] = dict(
        interpretation="Equal-sequence mean high-minus-low shared failure rate, at least 20 rows in each extreme bin; no target-size adjustment in this comparison",
        results=within,
    )
    write_json(output / "report.json", report)
    print(f"Saved failure reports and plots in {output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--tcn-checkpoint",
        type=Path,
        default=Path("experiments/tcn_large_resumed/best.pt"),
    )
    parser.add_argument(
        "--gru-checkpoint",
        type=Path,
        default=Path("experiments/gru_ema_std/best.pt"),
    )
    parser.add_argument(
        "--mlp-checkpoint",
        type=Path,
        help="optional third checkpoint",
    )
    parser.add_argument(
        "--failure-analysis",
        action="store_true",
        help="run inference and build failure reports (the default active mode)",
    )
    parser.add_argument(
        "--summarize-failures",
        action="store_true",
        help="rebuild reports from an existing prediction cache",
    )
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument(
        "--validation", type=Path, default=Path("datasets/valid.parquet")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=positive_int, default=1000)
    parser.add_argument("--chunk-size", type=positive_int, default=1024)
    parser.add_argument(
        "--inference-batch-size",
        type=positive_int,
        default=32,
    )
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()

    if args.summarize_failures:
        summarize_failure_cache(args.output, args.seed, args.bootstrap_replicates)
        return
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output directory is not empty; choose a new --output")
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    torch.set_num_threads(args.threads)

    paths = [("tcn", args.tcn_checkpoint), ("gru", args.gru_checkpoint)]
    if args.mlp_checkpoint is not None:
        paths.append(("mlp", args.mlp_checkpoint))
    predictors, checkpoints = {}, {}
    for name, path in paths:
        predictors[name], checkpoints[name] = load_predictor(
            path, name, device, args.chunk_size
        )
    args.output.mkdir(parents=True, exist_ok=True)
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    config.update(
        checkpoints=checkpoints,
        resolved_device=device,
        versions=dict(torch=torch.__version__, numpy=np.__version__),
        hidden_state=(
            "per-timestep input to final linear head; "
            "original features precede hidden columns"
        ),
    )
    run_failure_analysis(predictors, checkpoints, args, config)


if __name__ == "__main__":
    main()
