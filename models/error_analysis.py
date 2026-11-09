r"""Compare validation failures, or learn training-set residual corrections.

Run from the starterpack root:
    python -m models.error_analysis --output models/runs/tcn_gru_analysis
    python -m models.error_analysis --skip-residuals --output models/runs/comparison
    python -m models.error_analysis --failure-analysis \
        --gru-checkpoint models/runs/gru_ema_std/best.pt \
        --tcn-checkpoint models/runs/tcn_large_resumed/best.pt \
        --mlp-checkpoint models/runs/mlp_ema/best.pt --output models/analysis/failures
    python -m models.error_analysis --summarize-failures --output models/analysis/failures

Failure-analysis mode evaluates every validation sequence without an ensemble
or residual training. It saves scored predictions and causal input diagnostics,
global scores, sequence metrics, error overlaps, target/position/input cohorts,
and plots. Input scaling uses a fixed training sample. Input quartile boundaries
are chosen on one half of validation sequences and checked on the other half;
bootstrap intervals resample whole confirmation sequences. These exploratory
associations cannot establish causes, and the checkpoints were already selected
on full validation. A large miss means clipped absolute error >= 1; reports also
check thresholds 0.5 and 1.5. --summarize-failures reuses the prediction cache.

Validation uses need_prediction AND is_scored. Pearson correlations use pooled
rows separately for each target; WP always uses the official clipped scorer.
Disagreements include both prediction gaps and differences in squared error.
Position means and paired early/late comparisons describe within-sequence time,
not calendar time. Bootstrap intervals resample whole sequences, not rows.

Residual labels are clipped truth minus the raw 50/50 TCN/GRU ensemble.
Training uses MSE weighted by abs(clipped truth); early stopping maximizes
the official WP of ensemble plus correction, including zero correction. Three
correction experiments use both models' predictions, then add original inputs,
then add both models' pre-head hidden vectors. Corrections use strength 1;
validation reports their WP gains against the uncorrected ensemble.
Console output and history.csv record weighted MSE on the current stage's
training sample and the fixed tuning set at every iteration. Training samples
change between stages; their losses are not a fixed-sample learning curve.
Each stage fits 20 trees on 500 random fitting sequences and 4,000 eligible rows from
each by default. --sequences-per-stage and --train-rows control the sequence
count and total row budget. Only selected sequences are read each stage.
In the default residual-analysis mode, a seeded split reserves 20% of scored
validation sequences for tree early
stopping; the remaining 80% alone supplies all evaluation reports, including
with --skip-residuals. All training sequences remain eligible for fitting.
Early stopping uses all scored rows in its partition unless --holdout-rows
caps the sample. Fitting still uses in-sample neural-network training residuals;
existing neural checkpoints were already selected using full validation.
Staged boosting is an approximation to
full-data boosting. Best boosters, sample manifests, and feature gains are saved.

Inference uses models.train.run_epoch to batch independent sequences (default
32) and prefetch the next batch. --inference-batch-size
controls this parallelism; --chunk-size bounds each device inference window.
State carries across chunks within each sequence and resets between batches.
RAM holds a stage, a tuning sample, and bounded inference/prefetch batches.
By default (--no-cache), each stage runs inference only on sampled sequences,
including their warm-up and preceding rows, and retains only sampled rows.
The fixed tuning sample, ensemble predictions, and clipped targets are computed
once per experiment and kept in memory; tree scoring needs no neural inference.
No residual caches are read or written. Use --cache to opt into disk caching:
each checkpoint then has one complete compressed Parquet cache of all eligible
training rows: original inputs, hidden vectors, clipped-target residual labels,
raw predictions, and original-target weights. Warm-up
is processed during inference but excluded from training. Every stage samples
directly from this cache without opening the source data or running inference.
Cache identity depends on model/data, not stages, seeds, row budgets, or holdout
splits. Existing complete caches are reused; --cache-dir controls their location.
Use --train-rows to reduce RAM. This CLI does not set RLIMIT_AS because
PyTorch/CUDA reserve virtual address space; the standalone LightGBM CLI does.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import heapq
import json
import math
import tempfile
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from explore_features import positive_int
from models.adaptive_ema import calibrate_adaptive_ema
from models.resume import restored_model
from models.train import run_epoch
from models.train_lightgbm import (
    DEFAULT_SEQUENCES_PER_STAGE,
    MAX_TRAIN_ROWS,
    boosting_parameters,
    eligible_counts,
    sample_rows,
    sample_row_indices,
    sample_manifest,
    train_stages,
    write_json,
)
from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    METRIC_CLIP,
    GlobalAccumulator,
    weighted_pearson,
)

CORRECTION_EXPERIMENTS = "predictions_features_hidden"


def correction_feature_columns(predictors, experiment):
    if experiment not in CORRECTION_EXPERIMENTS:
        raise ValueError(f"Unknown correction experiment: {experiment}")
    columns = [
        f"{name}_prediction_{target}"
        for name in ("tcn", "gru")
        for target in TARGET_COLUMNS
    ]
    if experiment != "predictions":
        columns += FEATURE_COLUMNS
    if experiment == "predictions_features_hidden":
        columns += [
            f"{name}_hidden_{index}"
            for name in ("tcn", "gru")
            for index in range(predictors[name].head.in_features)
        ]
    return columns


def correction_features(raw, outputs, vectors, experiment):
    parts = [outputs[name] for name in ("tcn", "gru")]
    if experiment != "predictions":
        parts.append(raw)
    if experiment == "predictions_features_hidden":
        parts.extend(vectors[name] for name in ("tcn", "gru"))
    return np.concatenate(parts, axis=-1)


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
        hidden_vectors = np.empty(
            (*shape, self.head.in_features), dtype=np.float32
        )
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
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["features"] != FEATURE_COLUMNS or config["targets"] != list(
        TARGET_COLUMNS
    ):
        raise ValueError(
            "Checkpoint feature/target order does not match this starterpack"
        )
    if config.get("model", "gru") != architecture:
        raise ValueError(f"Expected a {architecture} checkpoint at {path}")
    model, _ = restored_model(SimpleNamespace(**config), checkpoint)
    return SequencePredictor(model, device, chunk_size), {
        "path": str(path.resolve()),
        "epoch": checkpoint["epoch"],
        "architecture": architecture,
        "checkpoint_metrics": checkpoint.get("metrics"),
    }


class Pearson:
    """Merge centered moments across batches, separately for each target."""

    def __init__(self):
        self.count = 0
        self.mean_x = np.zeros(2)
        self.mean_y = np.zeros(2)
        self.xx = np.zeros(2)
        self.yy = np.zeros(2)
        self.xy = np.zeros(2)

    def add(self, x, y):
        if not len(x):
            return
        x, y = x.astype(np.float64), y.astype(np.float64)
        mx, my = x.mean(axis=0), y.mean(axis=0)
        xc, yc = x - mx, y - my
        total = self.count + len(x)
        dx, dy = mx - self.mean_x, my - self.mean_y
        correction = self.count * len(x) / total
        self.xx += (xc * xc).sum(axis=0) + dx * dx * correction
        self.yy += (yc * yc).sum(axis=0) + dy * dy * correction
        self.xy += (xc * yc).sum(axis=0) + dx * dy * correction
        self.mean_x += dx * len(x) / total
        self.mean_y += dy * len(x) / total
        self.count = total

    def result(self):
        denominator = np.sqrt(self.xx * self.yy)
        return {
            target: (
                float(np.clip(self.xy[i] / denominator[i], -1, 1))
                if denominator[i] > 0
                else None
            )
            for i, target in enumerate(TARGET_COLUMNS)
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


class Disagreements:
    """Keep the global top K per target without retaining all validation rows."""

    def __init__(self, top_k):
        self.top_k = top_k
        self.heaps = {
            (kind, side): [] for kind in ("prediction", "error") for side in range(2)
        }

    def add(self, group, seq_ix, targets, tcn, gru, mask):
        steps = np.flatnonzero(mask)
        y, a, b = (array[mask].astype(np.float64) for array in (targets, tcn, gru))
        errors_a, errors_b = np.square(y - a), np.square(y - b)
        for (kind, side), heap in self.heaps.items():
            gaps = (
                np.abs(a[:, side] - b[:, side])
                if kind == "prediction"
                else np.abs(errors_a[:, side] - errors_b[:, side])
            )
            take = min(self.top_k, len(gaps))
            if not take:
                continue
            # Stable tie-breaking makes equal-gap reports reproducible.
            threshold = np.partition(gaps, len(gaps) - take)[len(gaps) - take]
            candidates = np.flatnonzero(gaps > threshold)
            ties = np.flatnonzero(gaps == threshold)[: take - len(candidates)]
            for index in np.concatenate((candidates, ties)):
                row = dict(
                    row_group=int(group),
                    seq_ix=int(seq_ix),
                    step_in_seq=int(steps[index]),
                    target=TARGET_COLUMNS[side],
                    truth=float(y[index, side]),
                    tcn_prediction=float(a[index, side]),
                    gru_prediction=float(b[index, side]),
                    tcn_residual=float(y[index, side] - a[index, side]),
                    gru_residual=float(y[index, side] - b[index, side]),
                    prediction_gap=float(abs(a[index, side] - b[index, side])),
                    tcn_squared_error=float(errors_a[index, side]),
                    gru_squared_error=float(errors_b[index, side]),
                    squared_error_gap_tcn_minus_gru=float(
                        errors_a[index, side] - errors_b[index, side]
                    ),
                    metric_weight=float(min(abs(y[index, side]), METRIC_CLIP)),
                )
                entry = (float(gaps[index]), -int(group), -int(steps[index]), row)
                if len(heap) < self.top_k:
                    heapq.heappush(heap, entry)
                elif entry[:3] > heap[0][:3]:
                    heapq.heapreplace(heap, entry)

    def rows(self, kind):
        return [
            entry[-1]
            for side in range(2)
            for entry in sorted(
                self.heaps[kind, side], key=lambda item: item[:3], reverse=True
            )
        ]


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


def residual_split(counts, holdout_sequences, seed):
    eligible = np.flatnonzero(counts)
    if len(eligible) <= holdout_sequences:
        raise ValueError(
            "The split needs at least one eligible sequence outside the holdout"
        )
    holdout = np.sort(
        np.random.default_rng(seed).choice(eligible, holdout_sequences, replace=False)
    )
    fitting = np.setdiff1d(eligible, holdout)
    return fitting, holdout


def validation_split(counts, seed):
    """Return evaluation/tuning groups, splitting whole scored sequences 80/20."""
    size = int(np.count_nonzero(counts))
    if size < 2:
        raise ValueError("Validation needs at least two sequences with scored rows")
    return residual_split(counts, math.ceil(0.2 * size), seed)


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
            handle = head.register_forward_pre_hook(
                lambda _module, args: captured.append(args[0].detach())
            ) if self.capture_vectors else None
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
    predictors, path, args, validation, on_batch, description, *, groups=None,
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


def prepare_residual_cache(predictor, name, args, counts):
    """Cache all eligible training rows, with one row group per source sequence."""
    stat = args.train.stat()
    identity = dict(
        format_version=3,
        predictor=predictor.cache_identity(),
        source=dict(
            path=str(args.train.resolve()),
            size=stat.st_size,
            mtime_ns=stat.st_mtime_ns,
            ctime_ns=stat.st_ctime_ns,
        ),
        features=predictor.feature_columns,
        targets=list(TARGET_COLUMNS),
        population="all need_prediction training rows",
        residual="clipped truth - raw prediction",
        weights="abs(clipped truth)",
    )
    encoded = json.dumps(identity, sort_keys=True).encode()
    key = hashlib.sha256(encoded).hexdigest()
    cache_dir = args.cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{name}_{key}.parquet"
    hidden_size = len(predictor.feature_columns) - len(FEATURE_COLUMNS)
    schema = pa.schema(
        [
            ("seq_ix", pa.int64()),
            ("step_in_seq", pa.int32()),
            (
                "original_state",
                pa.list_(pa.field("element", pa.float32()), len(FEATURE_COLUMNS)),
            ),
            ("hidden_state", pa.list_(pa.field("element", pa.float32()), hidden_size)),
            *[(f"residual_{target}", pa.float32()) for target in TARGET_COLUMNS],
            *[(f"prediction_{target}", pa.float32()) for target in TARGET_COLUMNS],
            *[(f"weight_{target}", pa.float32()) for target in TARGET_COLUMNS],
        ],
        metadata={b"identity": encoded},
    )
    if path.exists():
        with pq.ParquetFile(path) as parquet:
            if (
                not parquet.schema_arrow.equals(schema, check_metadata=True)
                or parquet.num_row_groups != len(counts)
                or any(
                    parquet.metadata.row_group(group).num_rows != int(count)
                    for group, count in enumerate(counts)
                )
            ):
                raise ValueError(f"Invalid residual cache: {path}")
        print(f"Reusing residual cache: {path}", flush=True)
        return path
    print(
        f"Caching all {int(counts.sum()):,} eligible training rows for {name}",
        flush=True,
    )
    with tempfile.NamedTemporaryFile(
        dir=cache_dir, prefix=f".{name}_", suffix=".partial", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with pq.ParquetWriter(
            temporary_path,
            schema,
            compression="zstd",
            use_dictionary=False,
            write_statistics=False,
        ) as writer:
            written = 0

            def write_batch(
                groups, sequence_ids, raw, targets, masks, outputs, vectors
            ):
                nonlocal written
                clipped = np.clip(targets, -METRIC_CLIP, METRIC_CLIP)
                residual = clipped - outputs[name]
                for index, group in enumerate(groups):
                    selected = np.flatnonzero(masks[index])
                    if group >= len(counts) or len(selected) != counts[group]:
                        raise ValueError(
                            "Training sequences or masks changed before caching"
                        )
                    original = np.ascontiguousarray(
                        raw[index, selected], dtype=np.float32
                    )
                    hidden = np.ascontiguousarray(
                        vectors[name][index, selected], dtype=np.float32
                    )
                    labels = np.asarray(residual[index, selected], dtype=np.float32)
                    predictions = outputs[name][index, selected]
                    weights = np.abs(clipped[index, selected])
                    if not all(
                        np.isfinite(values).all()
                        for values in (original, hidden, labels, predictions, weights)
                    ):
                        raise ValueError(
                            f"Nonfinite cached data in source row group {group}"
                        )
                    arrays = [
                        pa.array(
                            np.full(len(selected), sequence_ids[index], dtype=np.int64)
                        ),
                        pa.array(selected.astype(np.int32)),
                        pa.FixedSizeListArray.from_arrays(
                            pa.array(original.reshape(-1)), len(FEATURE_COLUMNS)
                        ),
                        pa.FixedSizeListArray.from_arrays(
                            pa.array(hidden.reshape(-1)), hidden_size
                        ),
                        *[
                            pa.array(values[:, side])
                            for values in (labels, predictions, weights)
                            for side in range(len(TARGET_COLUMNS))
                        ],
                    ]
                    writer.write_table(
                        pa.Table.from_arrays(arrays, schema=schema),
                        row_group_size=len(selected),
                    )
                    written += 1

            run_inference(
                {name: predictor}, args.train, args, False, write_batch, f"Cache {name}"
            )
            if written != len(counts):
                raise ValueError("Training sequence count changed before caching")
        updated = args.train.stat()
        if (updated.st_size, updated.st_mtime_ns, updated.st_ctime_ns) != (
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        ):
            raise ValueError("Training file changed while building the residual cache")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def sample_cached_residuals(
    path,
    predictor,
    args,
    counts,
    row_limit,
    seed,
    *,
    sequence_limit=None,
    include_auxiliary=False,
):
    """Read all sampled inputs and labels directly from the complete cache."""
    return sample_rows(
        path,
        counts,
        row_limit,
        seed,
        False,
        not args.no_progress,
        feature_columns=predictor.feature_columns,
        cached=True,
        sequence_limit=sequence_limit,
        cached_label_columns=(
            [
                f"{kind}_{target}"
                for kind in ("residual", "prediction", "weight")
                for target in TARGET_COLUMNS
            ]
            if include_auxiliary
            else None
        ),
    )


def sample_live_correction(
    predictors,
    experiment,
    args,
    counts,
    row_limit,
    seed,
    *,
    sequence_limit=None,
    validation=False,
    scoring_cache=None,
):
    """Infer only selected sequences in bounded batches, retaining sampled rows."""
    selections = list(
        sample_row_indices(counts, row_limit, seed, sequence_limit=sequence_limit)
    )
    indices_by_group = dict(selections)
    size = sum(len(indices) for _, indices in selections)
    features = np.empty(
        (size, len(correction_feature_columns(predictors, experiment))),
        dtype=np.float32,
    )
    residuals = np.empty((size, len(TARGET_COLUMNS)), dtype=np.float32)
    weights = np.empty_like(residuals)
    if scoring_cache is not None:
        scoring_cache["targets"] = np.empty_like(residuals)
        scoring_cache["ensemble"] = np.empty_like(residuals)
    offset, digest = 0, hashlib.sha256()

    def consume(groups, _ids, raw, targets, masks, outputs, vectors):
        nonlocal offset
        for index, group in enumerate(groups):
            eligible = np.flatnonzero(masks[index])
            if len(eligible) != counts[group]:
                raise ValueError("Sampling masks changed after counting rows")
            steps = eligible[indices_by_group[group]]
            end = offset + len(steps)
            predictions = {name: outputs[name][index, steps] for name in ("tcn", "gru")}
            hidden = {name: vectors[name][index, steps] for name in ("tcn", "gru")}
            features[offset:end] = correction_features(
                raw[index, steps], predictions, hidden, experiment
            )
            clipped = np.clip(targets[index, steps], -METRIC_CLIP, METRIC_CLIP)
            # Match the cached path's arithmetic as well as its sampled rows.
            residuals[offset:end] = (
                (clipped - predictions["tcn"]) + (clipped - predictions["gru"])
            ) * 0.5
            weights[offset:end] = np.abs(clipped)
            if scoring_cache is not None:
                scoring_cache["targets"][offset:end] = clipped
                scoring_cache["ensemble"][offset:end] = (
                    predictions["tcn"] + predictions["gru"]
                ) * 0.5
            digest.update(np.asarray([group], dtype="<i8").tobytes())
            digest.update(steps.astype("<i4").tobytes())
            offset = end

    path = args.validation if validation else args.train
    run_inference(
        predictors,
        path,
        args,
        validation,
        consume,
        (
            "Sample validation tuning inference"
            if validation
            else "Sample training inference"
        ),
        groups=list(indices_by_group),
    )
    if offset != size or not all(
        np.isfinite(values).all() for values in (features, residuals, weights)
    ):
        raise ValueError("Incomplete or nonfinite live correction sample")
    return (
        features,
        residuals,
        weights,
        sample_manifest(counts, selections, seed, validation, sequence_limit, digest),
    )


def sample_correction(
    predictors,
    cache_paths,
    experiment,
    args,
    counts,
    row_limit,
    seed,
    *,
    sequence_limit=None,
):
    """Sample either live inference or matching caches, using the same row selection."""
    if not cache_paths:
        return sample_live_correction(
            predictors,
            experiment,
            args,
            counts,
            row_limit,
            seed,
            sequence_limit=sequence_limit,
        )
    outputs, vectors, residuals = {}, {}, []
    raw = weights = manifest = None
    for name in ("tcn", "gru"):
        features, labels, sample = sample_cached_residuals(
            cache_paths[name],
            predictors[name],
            args,
            counts,
            row_limit,
            seed,
            sequence_limit=sequence_limit,
            include_auxiliary=True,
        )
        if manifest is not None:
            if manifest != sample or not np.array_equal(weights, labels[:, 4:6]):
                raise ValueError(
                    "Checkpoint caches do not describe identical sampled training rows"
                )
        else:
            raw, weights, manifest = (
                features[:, : len(FEATURE_COLUMNS)],
                labels[:, 4:6],
                sample,
            )
        outputs[name] = labels[:, 2:4]
        vectors[name] = features[:, len(FEATURE_COLUMNS) :]
        residuals.append(labels[:, :2])
    return (
        correction_features(raw, outputs, vectors, experiment),
        (residuals[0] + residuals[1]) * 0.5,
        weights,
        manifest,
    )


def corrected_wp_metric(targets, ensemble):
    """Score full predictions using fixed in-memory tuning inference outputs."""

    def metric(correction, _dataset):
        # Match the float32 addition used by compare_validation.
        prediction = ensemble + correction.astype(np.float32)
        return "corrected_wp", weighted_pearson(targets, prediction), True

    return metric


def fit_residuals(predictors, name, args, counts, tuning_counts, cache_paths):
    output = args.output / f"residual_{name}"
    output.mkdir()
    # Preserve residual labels; explicit original-target weights are supplied below.
    stage_args = SimpleNamespace(**{**vars(args), "output": output, "loss": "raw_mse"})
    feature_columns = correction_feature_columns(predictors, name)
    tuning_rows = (
        int(tuning_counts.sum()) if args.holdout_rows is None else args.holdout_rows
    )
    scoring_cache = {}
    tuning_x, tuning_y, tuning_weights, tuning_sample = sample_live_correction(
        predictors,
        name,
        args,
        tuning_counts,
        tuning_rows,
        args.seed,
        validation=True,
        scoring_cache=scoring_cache,
    )
    target_fevals = [
        corrected_wp_metric(
            scoring_cache["targets"][:, side], scoring_cache["ensemble"][:, side]
        )
        for side in range(len(TARGET_COLUMNS))
    ]
    baseline_scores = [
        weighted_pearson(
            scoring_cache["targets"][:, side], scoring_cache["ensemble"][:, side]
        )
        for side in range(len(TARGET_COLUMNS))
    ]
    params = boosting_parameters(stage_args, metric="l2")
    write_json(
        output / "config.json",
        dict(
            training_file=str(args.train.resolve()),
            fitting_row_groups=np.flatnonzero(counts).tolist(),
            holdout_file=str(args.validation.resolve()),
            holdout_row_groups=np.flatnonzero(tuning_counts).tolist(),
            tuning_sample=tuning_sample,
            residual_caches={
                key: str(path.resolve()) for key, path in cache_paths.items()
            },
            no_cache=not bool(cache_paths),
            features=feature_columns,
            parameters=params,
            baseline="50/50 raw TCN/GRU predictions",
            correction_strength=1.0,
            target="clipped truth - raw ensemble prediction",
            weights="abs(clipped truth)",
            sampling="random fitting sequence subset per stage; balanced random rows per sequence; stages may overlap",
            sequences_per_stage=args.sequences_per_stage,
            train_rows=args.train_rows,
            tuning_prediction_cache="in-memory ensemble predictions and clipped targets; computed once per experiment",
            zero_correction_wp=dict(zip(TARGET_COLUMNS, baseline_scores)),
            selection="maximum corrected-prediction WP on the 20% validation tuning partition, including zero correction; evaluation uses the other 80%",
        ),
    )

    def sampler(stage):
        return sample_correction(
            predictors,
            cache_paths,
            name,
            args,
            counts,
            args.train_rows,
            args.seed + stage,
            sequence_limit=args.sequences_per_stage,
        )

    states, completed = train_stages(
        stage_args,
        params,
        feature_columns,
        tuning_x,
        tuning_y,
        sampler,
        metric_name="validation_tuning_corrected_wp",
        higher_is_better=True,
        valid_weights=tuning_weights,
        baseline_scores=baseline_scores,
        target_fevals=target_fevals,
        selection_metric="corrected_wp",
        log_weighted_mse=True,
    )
    del tuning_x, tuning_y, tuning_weights, scoring_cache, target_fevals
    gc.collect()
    boosters = [
        (
            lgb.Booster(model_file=str(output / f"{target}.txt"))
            if state["best_iteration"]
            else None
        )
        for target, state in zip(TARGET_COLUMNS, states)
    ]
    importance = []
    for target, booster in zip(TARGET_COLUMNS, boosters):
        if booster is None:
            continue
        for feature, gain, splits in zip(
            feature_columns,
            booster.feature_importance("gain"),
            booster.feature_importance("split"),
        ):
            importance.append(
                dict(
                    target=target,
                    feature=feature,
                    source=(
                        "original"
                        if feature in FEATURE_COLUMNS
                        else "hidden" if "_hidden_" in feature else "prediction"
                    ),
                    gain=float(gain),
                    splits=int(splits),
                )
            )
    write_csv(
        output / "feature_importance.csv",
        sorted(importance, key=lambda row: -row["gain"]),
    )
    report = dict(
        completed_stages=completed,
        targets=dict(zip(TARGET_COLUMNS, states)),
        zero_correction_wp=dict(zip(TARGET_COLUMNS, baseline_scores)),
        zero_correction_targets=[
            target
            for target, booster in zip(TARGET_COLUMNS, boosters)
            if booster is None
        ],
    )
    write_json(output / "training.json", report)
    return boosters, report


def compare_validation(predictors, corrections, args, *, evaluation_groups=None):
    names = [*predictors, "ensemble"]
    all_names = names + [f"{name}_corrected" for name in corrections]
    totals = {name: Scores() for name in all_names}
    starts = list(range(0, SEQUENCE_LENGTH, args.position_bin_size))
    bins = {name: [Scores() for _ in starts] for name in all_names}
    correlations = {
        name: Pearson()
        for name in ("raw_predictions", "clipped_predictions", "residuals")
    }
    residual_correlations = {name: Pearson() for name in corrections}
    disagreements = Disagreements(args.top_k)
    sequence_rows = []
    drift = {
        (name, target, metric): []
        for name in all_names
        for target in TARGET_COLUMNS
        for metric in ("mse", "wp", "bias")
    }
    improvement = {
        (name, target): [] for name in corrections for target in TARGET_COLUMNS
    }
    steps = np.arange(SEQUENCE_LENGTH)

    def score_batch(
        groups, sequence_ids, raw, batch_targets, masks, batch_outputs, vectors
    ):
        residual_predictions = {}
        batch_outputs["ensemble"] = (batch_outputs["tcn"] + batch_outputs["gru"]) * 0.5
        for name, boosters in corrections.items():
            features = correction_features(raw, batch_outputs, vectors, name)
            flat = features.reshape(-1, features.shape[-1])
            correction = (
                np.column_stack(
                    [
                        (
                            booster.predict(flat, num_threads=args.threads)
                            if booster is not None
                            else np.zeros(len(flat))
                        )
                        for booster in boosters
                    ]
                )
                .astype(np.float32)
                .reshape(*raw.shape[:2], len(TARGET_COLUMNS))
            )
            residual_predictions[name] = correction
            batch_outputs[f"{name}_corrected"] = batch_outputs["ensemble"] + correction
            del features, flat, correction
        for index, group in enumerate(groups):
            seq_ix, targets, mask = (
                sequence_ids[index],
                batch_targets[index],
                masks[index],
            )
            outputs = {
                name: prediction[index] for name, prediction in batch_outputs.items()
            }
            if not mask.any():
                continue
            for name, correction in residual_predictions.items():
                residual_correlations[name].add(
                    (np.clip(targets, -METRIC_CLIP, METRIC_CLIP) - outputs["ensemble"])[
                        mask
                    ],
                    correction[index][mask],
                )
            correlations["raw_predictions"].add(
                outputs["tcn"][mask], outputs["gru"][mask]
            )
            correlations["clipped_predictions"].add(
                np.clip(outputs["tcn"][mask], -METRIC_CLIP, METRIC_CLIP),
                np.clip(outputs["gru"][mask], -METRIC_CLIP, METRIC_CLIP),
            )
            correlations["residuals"].add(
                (targets - outputs["tcn"])[mask], (targets - outputs["gru"])[mask]
            )
            disagreements.add(
                group, seq_ix, targets, outputs["tcn"], outputs["gru"], mask
            )
            row = dict(row_group=group, seq_ix=seq_ix, rows=int(mask.sum()))
            per_sequence = {}
            for name, prediction in outputs.items():
                totals[name].add(targets, prediction, mask)
                per_sequence[name] = sequence_scores(targets, prediction, mask)
                row.update(
                    {
                        f"{name}_{key}": value
                        for key, value in per_sequence[name].items()
                        if key != "rows"
                    }
                )
                for bin_index, start in enumerate(starts):
                    selected = (
                        mask
                        & (steps >= start)
                        & (steps < start + args.position_bin_size)
                    )
                    bins[name][bin_index].add(targets, prediction, selected)
                early = mask & (steps < args.position_bin_size)
                late = mask & (steps >= starts[-1])
                if early.any() and late.any() and len(starts) > 1:
                    first = sequence_scores(targets, prediction, early)
                    last = sequence_scores(targets, prediction, late)
                    for target in TARGET_COLUMNS:
                        for metric in ("mse", "wp", "bias"):
                            drift[name, target, metric].append(
                                last[f"{target}_{metric}"] - first[f"{target}_{metric}"]
                            )
            for name in corrections:
                for target in TARGET_COLUMNS:
                    improvement[name, target].append(
                        per_sequence["ensemble"][f"{target}_mse"]
                        - per_sequence[f"{name}_corrected"][f"{target}_mse"]
                    )
            row["mse_gap_tcn_minus_gru"] = row["tcn_mse"] - row["gru_mse"]
            row["wp_gap_tcn_minus_gru"] = (
                row["tcn_weighted_pearson"] - row["gru_weighted_pearson"]
            )
            row["mean_absolute_prediction_gap"] = float(
                np.abs(outputs["tcn"][mask] - outputs["gru"][mask]).mean()
            )
            sequence_rows.append(row)

    run_inference(
        predictors,
        args.validation,
        args,
        True,
        score_batch,
        "Validation comparison",
        groups=evaluation_groups,
    )
    if not sequence_rows:
        raise ValueError("Validation contains no scored rows")
    write_csv(
        args.output / "sequence_metrics.csv",
        sorted(sequence_rows, key=lambda row: -abs(row["mse_gap_tcn_minus_gru"])),
    )
    for kind in ("prediction", "error"):
        write_csv(
            args.output / f"top_{kind}_disagreements.csv", disagreements.rows(kind)
        )
    position_rows = [
        dict(
            model=name,
            start_step=start,
            end_step_exclusive=min(start + args.position_bin_size, SEQUENCE_LENGTH),
            **bins[name][index].result(),
        )
        for name in all_names
        for index, start in enumerate(starts)
    ]
    write_csv(args.output / "position_metrics.csv", position_rows)
    plot_positions(position_rows, args.output / "position_metrics.png")
    metrics = {name: scores.result() for name, scores in totals.items()}
    residual_report = {}
    for name in corrections:
        residual_report[name] = {
            "baseline": "ensemble",
            "residual_prediction_pearson": residual_correlations[name].result(),
            "validation_wp_improvement": {
                key: metrics[f"{name}_corrected"][key] - metrics["ensemble"][key]
                for key in ("weighted_pearson", "t0_wp", "t1_wp")
            },
            "validation_mse_reduction_fraction": {
                target: (
                    1
                    - metrics[f"{name}_corrected"][f"{target}_mse"]
                    / metrics["ensemble"][f"{target}_mse"]
                    if metrics["ensemble"][f"{target}_mse"] > 0
                    else None
                )
                for target in TARGET_COLUMNS
            },
            "paired_sequence_mse_improvement": {
                target: paired_interval(
                    improvement[name, target], args.seed, args.bootstrap_replicates
                )
                for target in TARGET_COLUMNS
            },
        }
    return dict(
        metrics=metrics,
        prediction_correlations={
            key: value.result() for key, value in correlations.items()
        },
        late_minus_early={
            name: {
                target: {
                    metric: paired_interval(
                        drift[name, target, metric],
                        args.seed,
                        args.bootstrap_replicates,
                    )
                    for metric in ("mse", "wp", "bias")
                }
                for target in TARGET_COLUMNS
            }
            for name in all_names
        },
        residual_generalization=residual_report,
        interpretation={
            "correlation": "pooled per-target Pearson; null for constant predictions",
            "bias": "mean raw truth minus prediction",
            "error_gap": "positive squared-error gap means GRU is better on that row",
            "time": "absolute step within sequence; early/late use first/last position bins",
            "intervals": "95% percentile bootstrap over sequences; equally weighted paired sequence means, not global WP",
            "residual_gain": "WP gains compare each strength-1 correction to the raw 50/50 ensemble; reported MSE remains raw",
            "residual_correlation": "correction versus clipped truth minus raw ensemble prediction; unweighted Pearson",
            "limitations": "descriptive comparisons, no multiplicity adjustment; existing neural checkpoints were selected using validation",
            "feature_importance": "split gain describes fitted trees, not causal or independent feature effects",
        },
    )


def plot_positions(rows, path):
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
    for name in dict.fromkeys(row["model"] for row in rows):
        selected = [row for row in rows if row["model"] == name]
        positions = [
            (row["start_step"] + row["end_step_exclusive"] - 1) / 2 for row in selected
        ]
        for side, target in enumerate(TARGET_COLUMNS):
            for column, (metric, label) in enumerate(
                (
                    ("mse", "Raw MSE"),
                    ("wp", "Weighted Pearson"),
                    ("bias", "Mean residual"),
                )
            ):
                axis = axes[side, column]
                axis.plot(
                    positions,
                    [row[f"{target}_{metric}"] for row in selected],
                    label=name,
                )
                axis.set(
                    title=f"{target}: {label}", xlabel="Step in sequence", ylabel=label
                )
                axis.grid(alpha=0.25)
    axes[0, 0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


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
        recent_volatility64=np.sqrt((cumulative[ends] - cumulative[starts]) / (ends - starts)),
        update_fraction=np.mean(changes != 0, axis=1),
        i0_price_jump=np.sqrt(np.square(changes[:, :22]).mean(axis=1)),
        i1_price_jump=np.sqrt(np.square(changes[:, 52:74]).mean(axis=1)),
        i0_volume_magnitude=np.sqrt(np.square(z[:, 22:44]).mean(axis=1)),
        i1_volume_magnitude=np.sqrt(np.square(z[:, 74:96]).mean(axis=1)),
        auxiliary_magnitude=np.sqrt(np.square(z[:, 104:]).mean(axis=1)),
    )
    conditions.update({name: raw[:, index] for index, name in enumerate(FEATURE_COLUMNS) if name.startswith("a")})
    return {name: values.astype(np.float32) for name, values in conditions.items()}


def failure_cache_table(group, sequence_id, targets, outputs, mask, conditions):
    """Store only scored rows, with identifiers for reproducible sequence plots."""
    count = int(mask.sum())
    columns = dict(
        row_group=np.full(count, group, np.int32),
        seq_ix=np.full(count, sequence_id, np.int64),
        step_in_seq=np.flatnonzero(mask).astype(np.int32),
    )
    columns.update({target: targets[mask, side] for side, target in enumerate(TARGET_COLUMNS)})
    columns.update({
        f"{name}_{target}": values[mask, side]
        for name, values in outputs.items() for side, target in enumerate(TARGET_COLUMNS)
    })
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
                row.update({f"{name}_{key}": value for key, value in sequence_scores(targets[index], values, mask).items() if key != "rows"})
            sequence_rows.append(row)
            table = failure_cache_table(group, sequence_id, targets[index], outputs, mask, input_conditions(raw[index], calibration))
            if writer is None:
                writer = pq.ParquetWriter(args.output / "predictions.parquet", table.schema, compression="zstd")
            writer.write_table(table)
        print(f"Compared {groups[-1] + 1} validation sequences; {sum(row['rows'] for row in sequence_rows):,} scored rows", flush=True)

    try:
        run_inference(predictors, args.validation, args, True, consume,
                      "Failure comparison", capture_vectors=False)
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
    config.update(diagnostic_scaling=calibration, validation_split="all sequences; no residual fitting")
    write_json(args.output / "config.json", config)
    metrics = collect_failure_predictions(predictors, args, calibration)
    report = dict(metrics=metrics, checkpoints=checkpoints)
    write_json(args.output / "report.json", report)
    report = summarize_failure_cache(args.output, args.seed, args.bootstrap_replicates)
    print(json.dumps({key: report[key] for key in ("metrics", "failures")}, indent=2, allow_nan=False))


def failure_arrays(frame, names, target):
    """Use the metric's clipping for local error diagnostics."""
    truth = np.clip(frame[target], -METRIC_CLIP, METRIC_CLIP)
    predictions = np.column_stack([np.clip(frame[f"{name}_{target}"], -METRIC_CLIP, METRIC_CLIP) for name in names])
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
            rows=len(truth), all_models_fail_rate=float(shared.mean()),
            any_model_fails_rate=float(failed.any(axis=1).mean()),
            independent_all_fail_rate=float(failed.mean(axis=0).prod()),
            shared_failure_weighted_error_share=diagnostic_ratio(weighted_errors[shared].sum(), weighted_errors.sum()),
            all_wrong_sign_large_target_rate=diagnostic_mean(wrong[large].all(axis=1)),
            all_fail_given_prediction_spread_below_025=diagnostic_mean(shared[np.ptp(predictions, axis=1) < 0.25]),
            models={name: dict(
                fail_rate=float(failed[:, index].mean()),
                fraction_of_failures_shared_by_all=diagnostic_ratio(shared.sum(), failed[:, index].sum()),
                clipped_mse=float(np.square(errors[:, index]).mean()),
                weighted_clipped_mse=diagnostic_ratio(weighted_errors[:, index].sum(), np.abs(truth).sum()),
                wrong_sign_large_target_rate=diagnostic_mean(wrong[large, index]),
                top_decile_absolute_error_threshold=float(cutoffs[index]),
            ) for index, name in enumerate(names)},
        )
        for left, right in combinations(range(len(names)), 2):
            correlations = dict(
                prediction_correlation=diagnostic_correlation(predictions[:, left], predictions[:, right]),
                clipped_residual_correlation=diagnostic_correlation(errors[:, left], errors[:, right]),
                squared_error_correlation=diagnostic_correlation(errors[:, left]**2, errors[:, right]**2),
            )
            for threshold in (0.5, 1.0, 1.5):
                a, b = absolute[:, left] >= threshold, absolute[:, right] >= threshold
                both = a & b
                pairs.append(dict(
                    target=target, model_a=names[left], model_b=names[right], threshold=threshold,
                    **correlations,
                    fail_a=float(a.mean()), fail_b=float(b.mean()), both_fail=float(both.mean()),
                    b_fails_given_a=diagnostic_ratio(both.sum(), a.sum()),
                    a_fails_given_b=diagnostic_ratio(both.sum(), b.sum()),
                    jaccard=diagnostic_ratio(both.sum(), (a | b).sum()),
                    b_top_decile_given_a=diagnostic_ratio((tails[:, left] & tails[:, right]).sum(), tails[:, left].sum()),
                ))
    return targets, pairs


def cohort_failure_metrics(truth, predictions, selected, names):
    """Describe a cohort without treating squared error as the official metric."""
    y, p = truth[selected], predictions[selected]
    if not len(y):
        return {}
    errors = p - y[:, None]
    failed = np.abs(errors) >= 1.0
    result = dict(rows=len(y), all_fail_rate=float(failed.all(axis=1).mean()),
                  mean_absolute_target=float(np.abs(y).mean()),
                  large_target_fraction=float((np.abs(y) >= 1.0).mean()))
    for index, name in enumerate(names):
        result.update({
            f"{name}_fail_rate": float(failed[:, index].mean()),
            f"{name}_wp": weighted_pearson(y, p[:, index]),
            f"{name}_clipped_mse": float(np.square(errors[:, index]).mean()),
            f"{name}_mean_prediction_aligned_with_truth": float((p[:, index] * np.sign(y)).mean()),
        })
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
                target_rows.append(dict(target=target, lower=low, upper=str(high), **metrics))
        edges = [99, 500, 1000, 2000, 5000, 10000, 15000, 20000]
        for low, high in zip(edges, edges[1:]):
            metrics = cohort_failure_metrics(truth, predictions, (steps >= low) & (steps < high), names)
            if metrics:
                position_rows.append(dict(target=target, start_step=low, end_step_exclusive=high, **metrics))
    return target_rows, position_rows


def bootstrap_rate_difference(groups, selected, bins, shared, replicates, seed):
    """High-minus-low failure rate CI, resampling whole confirmation sequences."""
    ids, inverse = np.unique(groups[selected], return_inverse=True)
    if len(ids) < 2:
        return dict(difference=None, ci95=None)
    bucket, failures = bins[selected], shared[selected]
    counts = np.column_stack([np.bincount(inverse, weights=bucket == value, minlength=len(ids)) for value in (0, bins.max())])
    misses = np.column_stack([np.bincount(inverse, weights=(bucket == value) & failures, minlength=len(ids)) for value in (0, bins.max())])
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
    return dict(difference=float(rates[1] - rates[0]), ci95=np.quantile(estimates, [0.025, 0.975]).tolist())


def condition_failure_cohorts(frame, names, seed, replicates):
    """Set input bins on one sequence half; check associations on the other."""
    groups = frame["row_group"]
    unique = np.unique(groups)
    shuffled = np.random.default_rng(seed).permutation(unique)
    discovery_groups = shuffled[:len(shuffled) // 2]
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
            for partition, eligible in (("all", np.ones(len(groups), bool)), ("confirmation", ~discovery)):
                for bucket in np.unique(bins):
                    selected = eligible & (bins == bucket)
                    metrics = cohort_failure_metrics(truth, predictions, selected, names)
                    if metrics:
                        rows.append(dict(condition=condition, target=target, partition=partition, bin=int(bucket), **metrics))
            for population, selected in (("all_targets", ~discovery), ("abs_target_ge_1", ~discovery & (np.abs(truth) >= 1))):
                interval = bootstrap_rate_difference(groups, selected, bins, shared, replicates, seed)
                contrasts.append(dict(condition=condition, target=target, population=population, high_minus_low=interval["difference"], ci95=interval["ci95"]))
    return rows, contrasts, dict(discovery_groups=sorted(discovery_groups.tolist()), confirmation_groups=sorted(shuffled[len(shuffled) // 2:].tolist()), cutpoints=cutpoints)


def sequence_failure_summary(frame, names):
    """Rank sequences by shared failure rate and metric-aligned squared error."""
    groups, first, inverse = np.unique(frame["row_group"], return_index=True, return_inverse=True)
    counts = np.bincount(inverse)
    rows = [dict(row_group=int(group), seq_ix=int(frame["seq_ix"][index]), rows=int(count)) for group, index, count in zip(groups, first, counts)]
    for target in TARGET_COLUMNS:
        truth, predictions, errors = failure_arrays(frame, names, target)
        shared = (np.abs(errors) >= 1).all(axis=1)
        rates = np.bincount(inverse, weights=shared) / counts
        total_weight = np.bincount(inverse, weights=np.abs(truth))
        weighted_error = np.abs(truth) * np.square(errors).mean(axis=1)
        losses = np.bincount(inverse, weights=weighted_error) / np.maximum(total_weight, 1e-12)
        for index, row in enumerate(rows):
            row[f"{target}_all_fail_rate"] = float(rates[index])
            row[f"{target}_mean_weighted_clipped_mse"] = float(losses[index])
    for row in rows:
        row["mean_all_fail_rate"] = float(np.mean([row[f"{target}_all_fail_rate"] for target in TARGET_COLUMNS]))
    return sorted(rows, key=lambda row: -row["mean_all_fail_rate"])


def sequence_score_comparison(output, names):
    """Compare sequence difficulty; these averages are not global WP scores."""
    with (output / "sequence_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    scores = np.array([[float(row[f"{name}_weighted_pearson"]) for name in names] for row in rows])
    count = math.ceil(0.1 * len(rows))
    worst = [set(np.argsort(scores[:, index])[:count]) for index in range(len(names))]
    pairs = [dict(model_a=names[left], model_b=names[right],
                  sequence_wp_correlation=diagnostic_correlation(scores[:, left], scores[:, right]),
                  worst_decile_overlap=len(worst[left] & worst[right]), worst_decile_count=count)
             for left, right in combinations(range(len(names)), 2)]
    return dict(sequences=len(rows), pairs=pairs)


def within_sequence_failure_difference(groups, low, high, shared, seed, replicates):
    """Pair extremes within sequences with at least 20 scored rows in each."""
    _, inverse = np.unique(groups, return_inverse=True)
    low_count = np.bincount(inverse, weights=low)
    high_count = np.bincount(inverse, weights=high)
    low_failed = np.bincount(inverse, weights=low & shared)
    high_failed = np.bincount(inverse, weights=high & shared)
    eligible = (low_count >= 20) & (high_count >= 20)
    differences = high_failed[eligible] / high_count[eligible] - low_failed[eligible] / low_count[eligible]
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
                bands.append(dict(condition=condition, target=target, lower=lower, upper=str(upper),
                                  low_rows=int(a.sum()), high_rows=int(b.sum()),
                                  low_all_fail_rate=diagnostic_mean(shared[a]),
                                  high_all_fail_rate=diagnostic_mean(shared[b])))
            interval = within_sequence_failure_difference(frame["row_group"], low, high, shared, seed, replicates)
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
                matrix[a, b], matrix[b, a] = row["b_fails_given_a"], row["a_fails_given_b"]
        axis = axes[side, 0]
        axis.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        for (a, b), value in np.ndenumerate(matrix):
            label = f"{value:.0%}" if np.isfinite(value) else "n/a"
            axis.text(b, a, label, ha="center", va="center", color="white" if value > 0.65 else "black")
        axis.set(xticks=range(len(names)), xticklabels=names, yticks=range(len(names)), yticklabels=names, title=f"{target}: P(column fails | row fails)", xlabel="Other model", ylabel="Failing model")
        rows = [r for r in conditions if r["target"] == target and r["condition"] == "recent_volatility64" and r["partition"] == "confirmation"]
        axis = axes[side, 1]
        for name in names:
            axis.plot([r["bin"] + 1 for r in rows], [r[f"{name}_fail_rate"] for r in rows], marker="o", label=name.upper(), color=colors[name])
        axis.plot([r["bin"] + 1 for r in rows], [r["all_fail_rate"] for r in rows], "k--", label="All models")
        axis.set(title=f"{target}: input-change volatility", xlabel="Volatility quartile (confirmation sequences)", ylabel="Fraction with clipped absolute error ≥ 1")
        axis.legend(fontsize=8)
        rows = [r for r in positions if r["target"] == target]
        axis = axes[side, 2]
        for name in names:
            axis.plot([(r["start_step"] + r["end_step_exclusive"]) / 2 for r in rows], [r[f"{name}_wp"] for r in rows], marker="o", label=name.upper(), color=colors[name])
        axis.set(title=f"{target}: performance through sequence", xlabel="Step in sequence", ylabel="Global WP within position bin")
        axis.legend(fontsize=8)
    figure.suptitle("Validation failure comparison — saved best checkpoints", fontsize=16)
    figure.tight_layout()
    figure.savefig(output / "failure_summary.png", dpi=160)
    plt.close(figure)


def plot_input_conditions(output, names, rows):
    """Show both the official metric and shared errors for observable conditions."""
    figure, axes = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
    labels = dict(a6="Additional input a6", input_magnitude="Standardized input magnitude",
                  recent_volatility64="Recent input-change volatility (64 rows)")
    colors = dict(gru="#3975bb", tcn="#d87828", mlp="#38875b")
    for column, (condition, label) in enumerate(labels.items()):
        selected = [row for row in rows if row["condition"] == condition and row["partition"] == "confirmation"]
        bins = sorted({row["bin"] for row in selected})
        for name in names:
            wp = [np.mean([row[f"{name}_wp"] for row in selected if row["bin"] == bucket]) for bucket in bins]
            axes[0, column].plot(np.array(bins) + 1, wp, marker="o", label=name.upper(), color=colors[name])
        failure = [np.mean([row["all_fail_rate"] for row in selected if row["bin"] == bucket]) for bucket in bins]
        axes[1, column].plot(np.array(bins) + 1, failure, marker="o", color="#703d82")
        for side in range(2):
            axes[side, column].set(xlabel="Input quartile: low → high", xticks=np.array(bins) + 1)
            axes[side, column].grid(alpha=0.2)
        axes[0, column].set(title=label, ylabel="WP averaged across targets")
        axes[1, column].set(ylabel="All-model failure rate, averaged across targets")
        axes[0, column].legend()
    figure.suptitle("Input conditions — checked on 50% of validation sequences", fontsize=15)
    figure.tight_layout()
    figure.savefig(output / "input_conditions.png", dpi=160)
    plt.close(figure)


def plot_failure_examples(frame, names, sequence_rows, output):
    """Show scored predictions without joining gaps in the scoring mask."""
    figure, axes = plt.subplots(3, 2, figsize=(16, 10), squeeze=False)
    # Include the worst sequence plus two other high-failure sequences.
    for row_index, row in enumerate(sequence_rows[:3]):
        sequence = {key: value[frame["row_group"] == row["row_group"]] for key, value in frame.items()}
        for side, target in enumerate(TARGET_COLUMNS):
            truth, predictions, errors = failure_arrays(sequence, names, target)
            worst = np.square(errors).min(axis=1).argmax()
            center = int(sequence["step_in_seq"][worst])
            selected = np.abs(sequence["step_in_seq"] - center) <= 200
            axis = axes[row_index, side]
            steps = sequence["step_in_seq"][selected]
            axis.scatter(steps, truth[selected], s=13, c="black", alpha=0.6, label="Clipped truth")
            for index, name in enumerate(names):
                axis.scatter(steps, predictions[selected, index], s=7, alpha=0.65, label=name.upper())
            axis.set(title=f"{target} · sequence {row['seq_ix']} · {row['rows']:,} scored rows total", xlabel="Step in sequence (selected shared-error window)", ylabel="Clipped value", ylim=(-2.15, 2.15))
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
    print("Checking input-condition associations across sequence partitions", flush=True)
    conditions, contrasts, split = condition_failure_cohorts(frame, names, seed, replicates)
    bands, within = matched_condition_checks(frame, names, split, seed, replicates)
    sequences = sequence_failure_summary(frame, names)
    for filename, rows in (("failure_overlap.csv", overlaps), ("target_magnitude.csv", target_rows), ("failure_positions.csv", positions), ("failure_conditions.csv", conditions), ("sequence_failures.csv", sequences)):
        write_csv(output / filename, rows)
    write_csv(output / "matched_target_conditions.csv", bands)
    plot_failure_summary(output, names, overlaps, conditions, positions)
    plot_input_conditions(output, names, conditions)
    plot_failure_examples(frame, names, sequences, output)
    report.update(failure_definition="abs(clip(prediction, -2, 2) - clip(target, -2, 2)) >= 1; separate from official Global WP", failures=targets, condition_contrasts=contrasts, condition_split=split,
                  limitations="Observational associations, not causes. Quartile thresholds use discovery sequences and intervals resample confirmation sequences. Checkpoints were already selected on full validation; confirmation is not an untouched test set. Multiple conditions are exploratory, without multiplicity adjustment. Target magnitude is retrospective, unavailable at inference.")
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
        "--tcn-checkpoint", type=Path, default=Path("models/runs/tcn/best.pt")
    )
    parser.add_argument(
        "--gru-checkpoint",
        type=Path,
        default=Path("models/runs/gru_2layer_cosine/best.pt"),
    )
    parser.add_argument("--mlp-checkpoint", type=Path,
                        help="optional third checkpoint for --failure-analysis")
    parser.add_argument("--failure-analysis", action="store_true",
                        help="compare failures on all validation sequences; no ensemble or residual fitting")
    parser.add_argument("--summarize-failures", action="store_true",
                        help="rebuild reports from an existing --output prediction cache, without inference")
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument(
        "--validation", type=Path, default=Path("datasets/valid.parquet")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("models/runs/residual_cache"),
        help="directory for complete training caches when --cache is enabled",
    )
    cache_mode = parser.add_mutually_exclusive_group()
    cache_mode.add_argument(
        "--no-cache",
        dest="no_cache",
        action="store_true",
        default=True,
        help="infer sampled training sequences on the fly without disk caches (default)",
    )
    cache_mode.add_argument(
        "--cache",
        dest="no_cache",
        action="store_false",
        help="build/reuse complete disk caches instead of per-stage inference",
    )
    parser.add_argument(
        "--skip-residuals",
        action="store_true",
        help="skip all three ensemble-correction experiments",
    )
    parser.add_argument(
        "--train-rows",
        type=positive_int,
        default=MAX_TRAIN_ROWS,
        help="row budget per stage, balanced across selected sequences (default/max: 2000000)",
    )
    parser.add_argument(
        "--sequences-per-stage",
        type=positive_int,
        default=DEFAULT_SEQUENCES_PER_STAGE,
        help="random training sequences per stage (default: 500)",
    )
    parser.add_argument(
        "--holdout-rows",
        type=positive_int,
        default=None,
        help="optional row cap for early stopping; default: all scored rows in 20%% of validation sequences",
    )
    parser.add_argument("--stages", type=positive_int, default=10)
    parser.add_argument(
        "--rounds-per-stage",
        type=positive_int,
        default=20,
        help="trees fitted before sampling new training sequences (default: 20)",
    )
    parser.add_argument("--patience", type=positive_int, default=100)
    parser.add_argument("--min-delta", type=float, default=0.0001)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--num-leaves", type=positive_int, default=31)
    parser.add_argument("--min-data-in-leaf", type=positive_int, default=100)
    parser.add_argument("--position-bin-size", type=positive_int, default=1000)
    parser.add_argument(
        "--top-k",
        type=positive_int,
        default=100,
        help="rows per target per disagreement report",
    )
    parser.add_argument("--bootstrap-replicates", type=positive_int, default=1000)
    parser.add_argument("--chunk-size", type=positive_int, default=1024)
    parser.add_argument(
        "--inference-batch-size",
        type=positive_int,
        default=32,
        help="independent sequences inferred together during sampling, caching, and validation (default: 32)",
    )
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-progress", action="store_true")
    args = parser.parse_args()
    if args.summarize_failures:
        summarize_failure_cache(args.output, args.seed, args.bootstrap_replicates)
        return
    if args.seed < 0 or not 2 <= args.num_leaves <= 255:
        parser.error(
            "seed must be nonnegative and num-leaves must be between 2 and 255"
        )
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning-rate must be finite and positive")
    if not math.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("min-delta must be finite and nonnegative")
    if args.train_rows > MAX_TRAIN_ROWS or args.threads > 8:
        parser.error("Use train-rows <= 2000000, threads <= 8")
    if args.position_bin_size >= SEQUENCE_LENGTH:
        parser.error("position-bin-size must be smaller than a sequence")
    if args.mlp_checkpoint is not None and not args.failure_analysis:
        parser.error("--mlp-checkpoint requires --failure-analysis")
    if not args.skip_residuals and args.train.samefile(args.validation):
        parser.error("Training and validation must use different files")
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
    predictors, checkpoints = {}, {}
    paths = [("tcn", args.tcn_checkpoint), ("gru", args.gru_checkpoint)]
    if args.mlp_checkpoint is not None:
        paths.append(("mlp", args.mlp_checkpoint))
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
        versions=dict(
            torch=torch.__version__, lightgbm=lgb.__version__, numpy=np.__version__
        ),
        hidden_state="per-timestep input to final linear head; original features precede hidden columns",
    )
    if args.failure_analysis:
        run_failure_analysis(predictors, checkpoints, args, config)
        return
    validation_counts = eligible_counts(args.validation, True, not args.no_progress)
    evaluation, tuning = validation_split(validation_counts, args.seed)
    tuning_counts = np.zeros_like(validation_counts)
    tuning_counts[tuning] = validation_counts[tuning]
    split = dict(
        seed=args.seed,
        tuning_fraction=0.2,
        unit="whole sequences with scored rows",
        tuning_row_groups=tuning.tolist(),
        evaluation_row_groups=evaluation.tolist(),
        tuning_eligible_rows=int(tuning_counts.sum()),
        evaluation_rows=int(validation_counts[evaluation].sum()),
        tuning_row_limit=args.holdout_rows,
        limitation="Neural checkpoints were previously selected using full validation",
    )
    config["validation_split"] = split
    write_json(args.output / "config.json", config)
    corrections, training = {}, {}
    if not args.skip_residuals:
        counts = eligible_counts(args.train, False, not args.no_progress)
        cache_paths = (
            {}
            if args.no_cache
            else {
                name: prepare_residual_cache(predictor, name, args, counts)
                for name, predictor in predictors.items()
            }
        )
        for name in CORRECTION_EXPERIMENTS:
            corrections[name], training[name] = fit_residuals(
                predictors, name, args, counts, tuning_counts, cache_paths
            )
    report = compare_validation(
        predictors, corrections, args, evaluation_groups=evaluation.tolist()
    )
    report["validation_split"] = split
    report["residual_training"] = training
    write_json(args.output / "report.json", report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
