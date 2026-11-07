r"""Screen EMA horizons, confirm them in a GRU, then test fast/slow combinations.

Reading the code: start at run(), which calls the experiment stages in order.
prepare_experiment handles splits/resume; run_probe_stage screens spans;
run_confirmation_stage trains the selected GRUs; freeze_selection precedes
evaluate_final_conditions; compare_final_conditions and save_report summarize results.
The feature classes and numerical helpers above these stages do the lower-level work.

From the starterpack root:
    python -m models.investigate_timescales --stage probe --output models/runs/timescales
    python -m models.investigate_timescales --stage all --resume --output models/runs/timescales

Default: spans 4/16/64/256/1024/4096, both fixed and volatility-scaled decay.
Every EMA includes the current row and resets to the first row of each sequence.
All 112 raw inputs are retained; EMA features are x_t - EMA_t. Times count rows.

Volatility is an input-change proxy, NOT a price-return estimate: the EW RMS of
first differences across all training-standardized input columns. At row t,
the previous row's volatility sets h_t / h_base = clip(v_ref / v_{t-1}, 1/4, 4).
--volatility-scaling direct uses v_{t-1} / v_ref instead. alpha_t is derived
from that half-life. The volatility estimator starts at the training reference,
uses --volatility-span, and updates through warm-up and unscored rows. Raw scales,
reference volatility, and probe/GRU feature scales use sampled TRAINING rows only.

MLPs predict targets directly using the existing 64/32 residual-network architecture
(no additive GRU prediction). All single-span inputs have 224 columns, including
zero padding in the raw-only control. Whole-sequence validation partitions are
early stopping, development selection, and final evaluation. The default split
matches predict_residual at the same --seed; --split-config reuses its manifest.

Development probe scores select --top-k spans per decay family and the best
fast and slow spans for one pair. GRUs use the existing train.fit, identical
training sequences, and --seeds (default two). With --top-k 1, exactly three
conditions are trained: best fixed, best adaptive, and the fast/slow pair.
There are no raw-only GRU runs, matched fixed controls, or drop-one runs.
The pair has 336 inputs versus 224 for singles, so its comparison also includes
the effect of extra model capacity. Choices are frozen in selection.json before
ANY final features, labels, or masks are read.

Artifacts include shared sample manifests/caches, train-fitted calibration,
per-model checkpoints/histories, probe and GRU rankings, sequence moments,
position diagnostics, paired sequence-bootstrap intervals, report.json and plots.
--stage probe never evaluates the final partition. --resume reuses completed
artifacts only with matching settings and source fingerprints. Incomplete model
runs are rejected rather than silently treated as completed. Full GRU confirmation
is intentionally substantial; the probe stage is the inexpensive first screen.
Caching uses --cache-batch-size (default 32) independently of GRU evaluation.
--cache-backend torch (default) uses the selected device; numpy provides an
alternative CPU implementation even while training models on CUDA. These settings
may change on resume without invalidating completed caches.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn
from tqdm import tqdm

from explore_features import positive_int
from models import train as trainer
from models.data import prefetch_batches
from models.feature_engineering import FEATURE_CALLBACKS
from models.history import plot_timescale_results as plot_results, write_csv
from models.loss import weighted_clipped_mse
from models.model_factory import build_model
from models.predict_residual import (
    ResidualMLP,
    predict_sample,
    sample_plan,
    same_dataset,
    score_sample,
    split_sequences,
    write_json,
)
from utils import N_FEATURES, SEQUENCE_LENGTH, WARMUP, GlobalAccumulator


class EMAState(NamedTuple):
    means: torch.Tensor
    previous: torch.Tensor
    variance: torch.Tensor

    def detach(self):
        return EMAState(*(value.detach() for value in self))


@torch.jit.script
def ema_scan(
    x: torch.Tensor,
    means: torch.Tensor,
    previous: torch.Tensor,
    variance: torch.Tensor,
    log_decay: torch.Tensor,
    adaptive: torch.Tensor,
    reference: torch.Tensor,
    volatility_alpha: float,
    min_ratio: float,
    max_ratio: float,
    inverse: bool,
    fresh: bool,
):
    deviations = torch.empty(
        (x.size(0), x.size(1), means.size(1), x.size(2)), dtype=x.dtype, device=x.device
    )
    for t in range(x.size(1)):
        row = x[:, t]
        volatility = variance.clamp_min(1e-12).sqrt()
        ratio = reference / volatility if inverse else volatility / reference
        ratio = ratio.clamp(min_ratio, max_ratio)
        ratio = torch.where(adaptive.unsqueeze(0), ratio.unsqueeze(1), 1.0)
        alpha = -torch.expm1(log_decay.unsqueeze(0) / ratio)
        means = means + alpha.unsqueeze(-1) * (row.unsqueeze(1) - means)
        deviations[:, t] = row.unsqueeze(1) - means
        if not (fresh and t == 0):
            innovation = (row - previous).square().mean(dim=-1)
            variance = variance + volatility_alpha * (innovation - variance)
        previous = row
    return deviations, means, previous, variance


class EMABank(nn.Module):
    """Compute all requested horizons in one causal pass, in standardized units.

    A spec is {"span": integer, "adaptive": bool}. Output blocks have shape
    [batch, time, 1 + number_of_specs, feature]; block zero is the raw input.
    """

    def __init__(self, specs, calibration):
        super().__init__()
        self.specs = specs
        self.register_buffer("raw_mean", torch.tensor(calibration["raw_mean"]))
        self.register_buffer("raw_scale", torch.tensor(calibration["raw_scale"]))
        self.register_buffer(
            "reference", torch.tensor(calibration["reference_volatility"])
        )
        self.register_buffer(
            "log_decay",
            torch.tensor([math.log1p(-2.0 / (spec["span"] + 1)) for spec in specs]),
        )
        self.register_buffer(
            "adaptive",
            torch.tensor([spec["adaptive"] for spec in specs], dtype=torch.bool),
        )
        self.volatility_alpha = 2.0 / (calibration["volatility_span"] + 1)
        self.min_ratio, self.max_ratio = calibration["horizon_ratio_bounds"]
        self.inverse = calibration["volatility_scaling"] == "inverse"

    def forward(self, inputs, state=None):
        x = (inputs - self.raw_mean) / self.raw_scale
        fresh = state is None
        if fresh:
            state = EMAState(
                x[:, 0, None, :].expand(-1, len(self.specs), -1).clone(),
                x[:, 0],
                self.reference.square().expand(len(x)).clone(),
            )
        if not self.specs:
            return x.unsqueeze(2), EMAState(state.means, x[:, -1], state.variance)
        deviations, means, previous, variance = ema_scan(
            x,
            *state,
            self.log_decay,
            self.adaptive,
            self.reference,
            self.volatility_alpha,
            self.min_ratio,
            self.max_ratio,
            self.inverse,
            fresh,
        )
        return torch.cat((x.unsqueeze(2), deviations), dim=2), EMAState(
            means, previous, variance
        )


def spec_name(spec):
    return ("adaptive" if spec["adaptive"] else "fixed") + f"_{spec['span']}"


class NumpyEMABank:
    """Inference-only CPU recurrence with in-place updates and reusable buffers.

    Mirrors EMABank's float32 arithmetic and state, avoiding small Torch ops at
    every row. The differentiable GRU callback continues to use EMABank.
    """

    def __init__(self, specs, calibration):
        bank = EMABank(specs, calibration)
        self.mean = bank.raw_mean.numpy()
        self.scale = bank.raw_scale.numpy()
        self.reference = bank.reference.numpy()
        self.log_decay = bank.log_decay.numpy()
        self.adaptive = bank.adaptive.numpy()
        self.volatility_alpha = np.float32(bank.volatility_alpha)
        self.min_ratio, self.max_ratio = bank.min_ratio, bank.max_ratio
        self.inverse = bank.inverse

    def __call__(self, inputs, state=None):
        x = (inputs - self.mean) / self.scale
        fresh = state is None
        if fresh:
            means = np.repeat(x[:, :1], len(self.log_decay), axis=1)
            previous = x[:, 0]
            variance = np.full(len(x), self.reference**2, dtype=np.float32)
        else:
            means, previous, variance = state
        blocks = np.empty(
            (*x.shape[:2], len(self.log_decay) + 1, x.shape[2]), dtype=np.float32
        )
        blocks[:, :, 0] = x
        difference = np.empty_like(means)
        for t in range(x.shape[1]):
            row = x[:, t]
            volatility = np.sqrt(np.maximum(variance, np.float32(1e-12)))
            ratio = (
                self.reference / volatility
                if self.inverse
                else volatility / self.reference
            )
            np.clip(ratio, self.min_ratio, self.max_ratio, out=ratio)
            ratios = np.where(self.adaptive[None], ratio[:, None], np.float32(1))
            alpha = -np.expm1(self.log_decay[None] / ratios)
            np.subtract(row[:, None], means, out=difference)
            difference *= alpha[:, :, None]
            means += difference
            np.subtract(row[:, None], means, out=blocks[:, t, 1:])
            if not (fresh and t == 0):
                innovation = np.square(row - previous).mean(axis=-1)
                variance += self.volatility_alpha * (innovation - variance)
            previous = row
        # Copy the final input row so state does not retain an entire chunk.
        return blocks, (means, previous.copy(), variance)


def feature_indices(slots, bank_specs):
    return [
        0,
        *(None if spec is None else 1 + bank_specs.index(spec) for spec in slots),
    ]


def selected_normalization(slots, bank_specs, normalization):
    mean, scale = [], []
    for index in feature_indices(slots, bank_specs):
        mean.extend(
            [0.0] * N_FEATURES if index is None else normalization["mean"][index]
        )
        scale.extend(
            [1.0] * N_FEATURES if index is None else normalization["scale"][index]
        )
    return dict(mean=mean, scale=scale)


class StudyFeatures(nn.Module):
    """Reusable GRU callback with train-fitted normalization and padded EMA slots.

    Each slot is an EMA spec or None for zero padding. Raw inputs are always
    included. Padding keeps parameter counts equal within each comparison:
    [spec] versus [None], or [fast, slow] versus [fast, None], for example.
    """

    def __init__(self, slots, calibration, normalization):
        super().__init__()
        specs = [spec for spec in slots if spec is not None]
        self.bank = EMABank(specs, calibration)
        self.indices = feature_indices(slots, specs)
        self.output_size = N_FEATURES * (1 + len(slots))
        self.register_buffer("mean", torch.tensor(normalization["mean"]))
        self.register_buffer("scale", torch.tensor(normalization["scale"]))

    def forward(self, features, state=None):
        blocks, state = self.bank(features, state)
        values = torch.cat(
            [
                (
                    torch.zeros_like(blocks[:, :, 0])
                    if index is None
                    else blocks[:, :, index]
                )
                for index in self.indices
            ],
            dim=-1,
        )
        return (values - self.mean) / self.scale, state


def fit_scaler(values, batch_size=8192):
    """Bounded-memory centered-moment fit over cached training samples only."""
    count, mean, m2 = (
        0,
        np.zeros(values.shape[1:], np.float64),
        np.zeros(values.shape[1:], np.float64),
    )
    for start in range(0, len(values), batch_size):
        batch = np.asarray(values[start : start + batch_size], dtype=np.float64)
        if not np.isfinite(batch).all():
            raise ValueError("Nonfinite cached training features")
        average = batch.mean(axis=0)
        delta, total = average - mean, count + len(batch)
        m2 += (
            np.square(batch - average).sum(axis=0)
            + delta * delta * count * len(batch) / total
        )
        mean += delta * len(batch) / total
        count = total
    scale = np.sqrt(m2 / count)
    return dict(mean=mean.tolist(), scale=np.where(scale > 1e-6, scale, 1.0).tolist())


def manifest(plan):
    return dict(
        groups=np.concatenate(
            [
                np.full(len(steps), group, dtype=np.int64)
                for group, (steps, _) in plan.items()
            ]
        ),
        steps=np.concatenate([steps for steps, _ in plan.values()]),
    )


def calibrate(parquet, plan, args):
    path = args.output / "calibration.json"
    if path.exists():
        return json.loads(path.read_text())
    size = sum(len(steps) for steps, _ in plan.values())
    raw = np.lib.format.open_memmap(
        args.output / "calibration_raw.npy",
        mode="w+",
        dtype="float32",
        shape=(size, N_FEATURES),
    )
    changes = np.lib.format.open_memmap(
        args.output / "calibration_changes.npy",
        mode="w+",
        dtype="float32",
        shape=(size, N_FEATURES),
    )
    groups = list(plan)
    batches = prefetch_batches(parquet, groups, args.inference_batch_size, False)
    for start, (x, _y, mask) in zip(
        range(0, len(groups), args.inference_batch_size),
        tqdm(batches, desc="Training calibration", disable=args.no_progress),
    ):
        for index, group in enumerate(groups[start : start + len(x)]):
            steps, destination = plan[group]
            if not mask[index, steps].all():
                raise ValueError("Calibration includes ineligible training rows")
            raw[destination] = x[index, steps]
            changes[destination] = x[index, steps] - x[index, steps - 1]
    raw.flush()
    changes.flush()
    normalization = fit_scaler(raw)
    scale = np.asarray(normalization["scale"])
    squared = 0.0
    for start in range(0, size, 8192):
        squared += np.square(
            changes[start : start + 8192].astype(np.float64) / scale
        ).sum()
    calibration = dict(
        raw_mean=normalization["mean"],
        raw_scale=normalization["scale"],
        reference_volatility=max(math.sqrt(squared / changes.size), 1e-6),
        volatility_span=args.volatility_span,
        volatility_scaling=args.volatility_scaling,
        horizon_ratio_bounds=args.horizon_ratio_bounds,
        definition="EW RMS of standardized input differences; lagged one row; train-only reference",
    )
    write_json(path, calibration)
    return calibration


def cached_batch_rows(x, y, mask, groups, plan, bank, chunk_size, device):
    """Yield sampled rows with one batched GPU-to-CPU transfer per nonempty chunk."""
    batch_indices = np.concatenate(
        [
            np.full(len(plan[group][0]), i, dtype=np.int64)
            for i, group in enumerate(groups)
        ]
    )
    steps = np.concatenate([plan[group][0] for group in groups])
    destinations = np.concatenate([plan[group][1] for group in groups])
    if not mask[batch_indices, steps].all():
        raise ValueError("Sample plan includes unscored/warm-up rows")
    state = None
    # Earlier unsampled rows still update EMA state; trailing rows are unnecessary.
    for start in range(0, int(steps.max()) + 1, chunk_size):
        end = min(SEQUENCE_LENGTH, start + chunk_size)
        inputs = x[:, start:end]
        if isinstance(bank, nn.Module):
            inputs = torch.from_numpy(np.ascontiguousarray(inputs)).to(device)
        blocks, state = bank(inputs, state)
        selected = (steps >= start) & (steps < end)
        if not selected.any():
            continue
        rows, times = batch_indices[selected], steps[selected]
        if isinstance(blocks, torch.Tensor):
            indices = torch.from_numpy(np.stack((rows, times - start))).to(device)
            features = blocks[indices[0], indices[1]].cpu().numpy()
        else:
            features = blocks[rows, times - start]
        yield destinations[selected], features, y[rows, times]


def cache_samples(parquet, plan, name, specs, calibration, args, device, *, scored):
    directory = args.output / "cache" / name
    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / "complete.json"
    if not completed.exists():
        size = sum(len(steps) for steps, _ in plan.values())
        values = np.lib.format.open_memmap(
            directory / "features.npy",
            mode="w+",
            dtype="float32",
            shape=(size, len(specs) + 1, N_FEATURES),
        )
        labels = np.lib.format.open_memmap(
            directory / "targets.npy", mode="w+", dtype="float32", shape=(size, 2)
        )
        backend = args.cache_backend
        bank = (
            NumpyEMABank(specs, calibration)
            if backend == "numpy"
            else EMABank(specs, calibration).to(device).eval()
        )
        batch_size = args.cache_batch_size
        print(
            f"Cache {name}: backend={backend}, device={'cpu' if backend == 'numpy' else device}, "
            f"batch_size={batch_size}",
            flush=True,
        )
        groups = list(plan)
        batches = prefetch_batches(parquet, groups, batch_size, scored)
        with torch.no_grad():
            for offset, (x, y, mask) in zip(
                range(0, len(groups), batch_size),
                tqdm(batches, desc=f"Cache {name}", disable=args.no_progress),
            ):
                for destinations, features, targets in cached_batch_rows(
                    x,
                    y,
                    mask,
                    groups[offset : offset + len(x)],
                    plan,
                    bank,
                    args.chunk_size,
                    device,
                ):
                    values[destinations] = features
                    labels[destinations] = targets
        values.flush()
        labels.flush()
        np.savez_compressed(directory / "samples.npz", **manifest(plan))
        write_json(completed, dict(rows=size, specs=specs))
    return (
        np.load(directory / "features.npy", mmap_mode="r"),
        np.load(directory / "targets.npy", mmap_mode="r"),
    )


def assemble(values, slots, specs):
    return np.concatenate(
        [
            (
                np.zeros((len(values), N_FEATURES), dtype=np.float32)
                if index is None
                else values[:, index]
            )
            for index in feature_indices(slots, specs)
        ],
        axis=-1,
    )


_COUNTS = ("blocks_seen", "selected_rows", "nonempty_blocks")
_MOMENTS = ("weight", "mean_y", "mean_p", "m2_y", "m2_p", "cross")
_SCORES = ("t0", "t1", "weighted_pearson")


def pack_moments(accumulator):
    """Return one sequence's three counts and six target-wise moment pairs."""
    return np.concatenate(
        (
            [getattr(accumulator, name) for name in _COUNTS],
            *(getattr(accumulator, name) for name in _MOMENTS),
        )
    ).astype(np.float64)


def merge_moments(sequence_moments):
    """Merge a [sequence, 15] array; repeated entries implement resampling."""
    values = np.asarray(sequence_moments, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 15:
        raise ValueError("Expected moments with shape [sequence, 15]")
    result = GlobalAccumulator()
    for name, count in zip(_COUNTS, values[:, :3].sum(axis=0)):
        setattr(result, name, int(count))
    weight, mean_y, mean_p, m2_y, m2_p, cross = (
        values[:, 3:].reshape(-1, 6, 2).transpose(1, 0, 2)
    )
    result.weight = weight.sum(axis=0)
    for name, mean in (("mean_y", mean_y), ("mean_p", mean_p)):
        setattr(
            result,
            name,
            np.divide(
                (weight * mean).sum(axis=0),
                result.weight,
                out=np.zeros(2),
                where=result.weight > 0,
            ),
        )
    dy, dp = mean_y - result.mean_y, mean_p - result.mean_p
    result.m2_y = (m2_y + weight * dy * dy).sum(axis=0)
    result.m2_p = (m2_p + weight * dp * dp).sum(axis=0)
    result.cross = (cross + weight * dy * dp).sum(axis=0)
    return result


def paired_bootstrap(candidate, baseline, *, seed=42, replicates=1000):
    """CI for candidate-minus-baseline global WP, averaged across fixed seeds.

    Inputs have shape [seed, sequence, 15]; corresponding sequences and seeds
    must align. Each bootstrap draw resamples the same sequences for every
    model and seed. These intervals cover sequence sampling, not seed variance.
    """
    candidate, baseline = (
        np.asarray(x, dtype=np.float64) for x in (candidate, baseline)
    )
    if (
        candidate.shape != baseline.shape
        or candidate.ndim != 3
        or candidate.shape[2] != 15
        or not all(candidate.shape[:2])
    ):
        raise ValueError("Expected matching [seed, sequence, 15] moment arrays")
    if not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    # Counts and target moments must match across models and initialization seeds.
    mask_columns = [0, 1, 2, 3, 4, 5, 6, 9, 10]
    reference = baseline[:1, :, mask_columns]
    for values in (candidate, baseline):
        if not np.allclose(
            values[:, :, mask_columns], reference, rtol=1e-10, atol=1e-10
        ):
            raise ValueError("Models and seeds must use the same scored sequences")

    def score(values, indices):
        scores = [merge_moments(run[indices]).result() for run in values]
        return np.mean([[s[name] for name in _SCORES] for s in scores], axis=0)

    sequences = candidate.shape[1]
    indices = np.arange(sequences)
    base, fitted = score(baseline, indices), score(candidate, indices)
    rng = np.random.default_rng(seed)
    draws = []
    if sequences > 1:
        for _ in range(replicates):
            indices = rng.integers(sequences, size=sequences)
            if baseline[0, indices, 1].sum() > 0:
                draws.append(score(candidate, indices) - score(baseline, indices))
    intervals = np.quantile(draws, [0.025, 0.975], axis=0) if draws else None
    return dict(
        seeds=len(candidate),
        sequences=sequences,
        replicates=len(draws),
        baseline=dict(zip(_SCORES, base.tolist())),
        candidate=dict(zip(_SCORES, fitted.tolist())),
        improvement=dict(zip(_SCORES, (fitted - base).tolist())),
        ci95={
            name: intervals[:, i].tolist() if intervals is not None else None
            for i, name in enumerate(_SCORES)
        },
        uncertainty="Paired sequence bootstrap; mean global WP over fixed seeds; excludes seed uncertainty",
    )


def train_probe_epoch(model, optimizer, features, targets, rng, batch_size, device):
    """Fit one shuffled pass and return the mean weighted loss."""
    model.train()
    total = 0.0
    order = rng.permutation(len(features))
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        inputs = torch.from_numpy(features[indices]).to(device)
        labels = torch.from_numpy(np.array(targets[indices])).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = weighted_clipped_mse(model(inputs), labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite probe loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * len(indices)
    return total / len(features)


def fit_probe(name, slots, caches, specs, normalization, args, device):
    """Train one feature condition, stop on early-stop WP, and score development."""
    directory = args.output / "probes" / name
    completed = directory / "complete.json"
    if completed.exists():
        return json.loads(completed.read_text())
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(
            f"Incomplete probe run: {directory}; use a new output directory"
        )
    directory.mkdir(parents=True, exist_ok=True)
    norm = selected_normalization(slots, specs, normalization)
    torch.manual_seed(args.seeds[0])
    model = ResidualMLP(len(norm["mean"])).to(device)
    with torch.no_grad():
        model.mean.copy_(torch.tensor(norm["mean"], device=device))
        model.scale.copy_(torch.tensor(norm["scale"], device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.probe_learning_rate, weight_decay=args.weight_decay
    )
    fitting = assemble(caches["train"][0], slots, specs)
    stopping = assemble(caches["early_stop"][0], slots, specs)
    best, stale, history = -math.inf, 0, []
    rng = np.random.default_rng(args.seeds[0])
    for epoch in range(1, args.probe_epochs + 1):
        train_loss = train_probe_epoch(
            model,
            optimizer,
            fitting,
            caches["train"][1],
            rng,
            args.probe_batch_size,
            device,
        )
        scores = score_sample(
            caches["early_stop"][1],
            predict_sample(
                model,
                stopping,
                args.probe_batch_size,
                device,
            ),
        )
        history.append(dict(epoch=epoch, train_loss=train_loss, **scores))
        write_csv(directory / "history.csv", history)
        if scores["weighted_pearson"] > best + args.min_delta:
            best, stale = scores["weighted_pearson"], 0
            torch.save(
                dict(
                    model_state_dict=model.state_dict(),
                    input_size=fitting.shape[1],
                    slots=slots,
                    epoch=epoch,
                    early_stop=scores,
                    seed=args.seeds[0],
                ),
                directory / "best.pt",
            )
        else:
            stale += 1
        print(
            f"Probe {name} epoch {epoch}: loss {train_loss:.6f}; stopping WP {scores['weighted_pearson']:.6f}",
            flush=True,
        )
        if stale >= args.probe_patience:
            break
    saved = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(saved["model_state_dict"])
    del fitting, stopping
    development = assemble(caches["development"][0], slots, specs)
    scores = score_sample(
        caches["development"][1],
        predict_sample(
            model,
            development,
            args.probe_batch_size,
            device,
        ),
    )
    result = dict(
        name=name,
        slots=slots,
        epoch=saved["epoch"],
        seed=args.seeds[0],
        development=scores,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    write_json(completed, result)
    return result


@contextmanager
def registered_features(factory):
    """Use train.fit's existing extension point, restoring the shared registry."""
    key = "investigate_timescales"
    if key in FEATURE_CALLBACKS:
        raise ValueError(f"Feature registry key already in use: {key}")
    FEATURE_CALLBACKS[key] = factory
    try:
        yield key
    finally:
        del FEATURE_CALLBACKS[key]


def load_gru(path, device):
    """Reconstruct an experiment checkpoint without editing the global registry."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = saved["config"]
    callback = StudyFeatures(
        config["timescale_slots"], config["timescale_calibration"],
        config["timescale_normalization"],
    )
    model, _ = build_model(argparse.Namespace(**config), compute_features=callback)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).eval()


def evaluate_model(model, parquet, groups, args, device, directory):
    """Official global WP plus per-sequence moments and within-sequence bins."""
    directory.mkdir(parents=True, exist_ok=True)
    completed = directory / "metrics.json"
    if completed.exists():
        return json.loads(completed.read_text())
    sequence_stats = []
    positions = [GlobalAccumulator() for _ in range(len(args.position_boundaries) - 1)]
    steps = np.arange(SEQUENCE_LENGTH)

    def consume(batch_groups, _inputs, targets, masks, predictions):
        for _group, y, mask, p in zip(batch_groups, targets, masks, predictions):
            accumulator = GlobalAccumulator()
            accumulator.add(y, p, mask)
            sequence_stats.append(pack_moments(accumulator))
            for accumulator, left, right in zip(
                positions, args.position_boundaries, args.position_boundaries[1:]
            ):
                accumulator.add(y, p, mask & (steps >= left) & (steps < right))

    result = trainer.run_epoch(
        model,
        parquet,
        groups,
        batch_size=args.inference_batch_size,
        chunk_size=args.chunk_size,
        device=device,
        progress=not args.no_progress,
        on_batch=consume,
        description=directory.parent.name + "/" + directory.name,
    )
    result["position_bins"] = {
        f"{left}:{right}": acc.result() if acc.selected_rows else None
        for left, right, acc in zip(
            args.position_boundaries, args.position_boundaries[1:], positions
        )
    }
    np.save(directory / "sequence_moments.npy", np.stack(sequence_stats))
    write_json(completed, result)
    return result


def fit_gru(
    name, slots, seed, specs, calibration, normalization, partitions, args, device
):
    directory = args.output / "grus" / name / f"seed_{seed}"
    completed = directory / "complete.json"
    if completed.exists():
        return json.loads(completed.read_text())
    if directory.exists() and any(directory.iterdir()):
        raise ValueError(f"Incomplete GRU run: {directory}; use a new output directory")
    norm = selected_normalization(slots, specs, normalization)
    with registered_features(lambda: StudyFeatures(slots, calibration, norm)) as key:
        training = argparse.Namespace(
            train=args.train,
            validation=args.validation,
            output=directory,
            train_sequences=None,
            valid_sequences=None,
            normalize=False,
            normalization_cache=None,
            model="gru",
            hidden_size=args.gru_hidden_size,
            layers=1,
            dropout=args.dropout,
            feature_engineering=key,
            batch_size=args.gru_batch_size,
            chunk_size=args.chunk_size,
            epochs=args.gru_epochs,
            patience=args.gru_patience,
            min_delta=args.min_delta,
            monitor="wp",
            loss="weighted_clipped_mse",
            learning_rate=args.gru_learning_rate,
            weight_decay=args.weight_decay,
            min_lr=args.min_lr,
            no_lr_scheduler=False,
            seed=seed,
            threads=args.threads,
            device=str(device),
            no_progress=args.no_progress,
            timescale_slots=slots,
            timescale_calibration=calibration,
            timescale_normalization=norm,
        )
        trainer.fit(
            training,
            train_groups=partitions["train"],
            valid_groups=partitions["early_stop"],
        )
    model = load_gru(directory / "best.pt", device)
    with pq.ParquetFile(args.validation) as valid:
        development = evaluate_model(
            model,
            valid,
            partitions["development"],
            args,
            device,
            directory / "development",
        )
    result = dict(
        name=name,
        slots=slots,
        seed=seed,
        development=development,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    write_json(completed, result)
    return result


def aggregate_runs(runs, split="development"):
    return dict(
        mean={
            key: float(np.mean([run[split][key] for run in runs])) for key in _SCORES
        },
        seed_std={
            key: (
                float(np.std([run[split][key] for run in runs], ddof=1))
                if len(runs) > 1
                else None
            )
            for key in _SCORES
        },
        seeds=[run["seed"] for run in runs],
        slots=runs[0]["slots"],
    )


def shortlist(probes, specs, args):
    """Select fixed/adaptive finalists and a pair using only MLP development WP."""
    ranked = sorted(
        (p for p in probes if p["name"] != "raw"),
        key=lambda p: p["development"]["weighted_pearson"],
        reverse=True,
    )
    chosen = {}
    fast_spans = set(args.spans[: len(args.spans) // 2])
    for subset in (
        [p for p in ranked if not p["slots"][0]["adaptive"]],
        [p for p in ranked if p["slots"][0]["adaptive"]],
    ):
        for result in subset[: args.top_k]:
            chosen[result["name"]] = result["slots"]
    pair = []
    for fast in (True, False):
        winner = next(
            p for p in ranked if (p["slots"][0]["span"] in fast_spans) == fast
        )
        pair.append(winner["slots"][0])
    chosen["pair"] = pair
    return chosen


def source_identity(path):
    stat = path.stat()
    return dict(path=str(path.resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def prepare_partitions(train, valid, args):
    training, train_ids = split_sequences(
        train,
        [1.0],
        ["train"],
        seed=args.seed,
        sequences=args.train_sequences,
        progress=not args.no_progress,
    )
    names = ("early_stop", "development", "evaluation")
    if args.split_config is None:
        validation, valid_ids = split_sequences(
            valid, [1 / 3] * 3, names, seed=args.seed + 1, progress=not args.no_progress
        )
    else:
        saved = json.loads(args.split_config.read_text())
        old_names = ("gru_validation", "predictor_validation", "evaluation")
        validation = {
            new: sorted(saved["partitions"][old]) for new, old in zip(names, old_names)
        }
        for old in old_names:
            if not same_dataset(saved["partition_sources"][old], args.validation):
                raise ValueError(
                    "Split manifest refers to a different validation source"
                )
        available, valid_ids = split_sequences(
            valid,
            [1.0],
            ["validation"],
            seed=args.seed + 1,
            progress=not args.no_progress,
        )
        flat = sum(validation.values(), [])
        if (
            any(not groups for groups in validation.values())
            or sorted(flat) != available["validation"]
        ):
            raise ValueError(
                "Validation partitions must be disjoint, nonempty, and exhaustive"
            )
    return {**training, **validation}, dict(train=train_ids, validation=valid_ids)


def prepare_experiment(args):
    """Create sequence partitions, or validate and reload a resumable run."""
    if args.train.samefile(args.validation):
        raise ValueError("Training and official validation must be separate files")
    settings = {
        key: str(value.resolve()) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key
        not in (
            "resume",
            "stage",
            "device",
            "threads",
            "no_progress",
            "cache_batch_size",
            "cache_backend",
        )
    }
    sources = dict(
        train=source_identity(args.train), validation=source_identity(args.validation)
    )
    config_path = args.output / "config.json"
    if args.output.exists() and any(args.output.iterdir()):
        if not args.resume or not config_path.exists():
            raise FileExistsError("Output is not empty; use a new --output or --resume")
        config = json.loads(config_path.read_text())
        if (
            config["arguments"] != settings
            or config["sources"] != sources
            or config.get("version") != 2
        ):
            raise ValueError(
                "Resume requires identical experiment settings, experiment version, and unchanged datasets"
            )
        if args.split_config is not None and config.get(
            "split_source"
        ) != source_identity(args.split_config):
            raise ValueError("The split manifest changed since the experiment started")
        partitions = config["partitions"]
    else:
        with pq.ParquetFile(args.train) as train, pq.ParquetFile(
            args.validation
        ) as valid:
            if "is_scored" not in valid.schema_arrow.names:
                raise ValueError("Validation must include is_scored")
            partitions, ids = prepare_partitions(train, valid, args)
        args.output.mkdir(parents=True, exist_ok=True)
        config = dict(
            version=2,
            arguments=settings,
            sources=sources,
            partitions=partitions,
            sequence_ids=ids,
            split_source=(
                source_identity(args.split_config) if args.split_config else None
            ),
        )
        write_json(config_path, config)
    return partitions


def prepare_probe_data(partitions, specs, args, device):
    """Sample shared rows and fit feature scales using training data only."""
    with pq.ParquetFile(args.train) as train, pq.ParquetFile(args.validation) as valid:
        plans = {
            "train": sample_plan(partitions["train"], args.train_rows, args.seed + 2),
            "early_stop": sample_plan(
                partitions["early_stop"],
                args.validation_rows,
                args.seed + 3,
                validation_parquet=valid,
            ),
            "development": sample_plan(
                partitions["development"],
                args.validation_rows,
                args.seed + 4,
                validation_parquet=valid,
            ),
        }
        calibration = calibrate(train, plans["train"], args)
        caches = {
            name: cache_samples(
                train if name == "train" else valid,
                plan,
                name,
                specs,
                calibration,
                args,
                device,
                scored=name != "train",
            )
            for name, plan in plans.items()
        }
    normalization = fit_scaler(caches["train"][0])
    write_json(args.output / "feature_normalization.json", normalization)
    return caches, calibration, normalization


def run_probe_stage(partitions, specs, args, device):
    """Screen every span with an MLP and save the GRU shortlist."""
    probes_path = args.output / "probe_summary.json"
    if args.stage == "confirm" and not probes_path.exists():
        raise ValueError(
            "--stage confirm requires a completed probe stage; first use --stage probe or all"
        )
    if probes_path.exists():
        probes = json.loads(probes_path.read_text())
        calibration = json.loads((args.output / "calibration.json").read_text())
        normalization = json.loads(
            (args.output / "feature_normalization.json").read_text()
        )
    else:
        caches, calibration, normalization = prepare_probe_data(
            partitions, specs, args, device
        )
        probes = [fit_probe("raw", [None], caches, specs, normalization, args, device)]
        for spec in specs:
            probes.append(
                fit_probe(
                    spec_name(spec), [spec], caches, specs, normalization, args, device
                )
            )
        write_json(probes_path, probes)
        del caches
    probe_baseline = probes[0]["development"]["weighted_pearson"]
    write_csv(
        args.output / "probe_ranking.csv",
        [
            dict(
                name=p["name"],
                **p["development"],
                improvement=p["development"]["weighted_pearson"] - probe_baseline,
            )
            for p in sorted(
                probes, key=lambda p: p["development"]["weighted_pearson"], reverse=True
            )
        ],
    )
    chosen = shortlist(probes, specs, args)
    write_json(args.output / "shortlist.json", chosen)
    plot_results(probes, {}, args.output / "probe_timescales.png")
    return probes, chosen, calibration, normalization


def fit_gru_conditions(
    conditions, specs, calibration, normalization, partitions, args, device
):
    """Train each feature condition with the same initialization seeds."""
    return {
        name: [
            fit_gru(
                name,
                slots,
                seed,
                specs,
                calibration,
                normalization,
                partitions,
                args,
                device,
            )
            for seed in args.seeds
        ]
        for name, slots in conditions.items()
    }


def run_confirmation_stage(
    chosen, specs, calibration, normalization, partitions, args, device
):
    """Train exactly the shortlisted conditions, without adding control runs."""
    print(
        f"Confirmation plan: {len(chosen)} conditions, "
        f"each with {len(args.seeds)} seeds: {len(chosen) * len(args.seeds)} GRU runs "
        f"of at most {args.gru_epochs} epochs (completed runs are reused).",
        flush=True,
    )
    runs = fit_gru_conditions(
        chosen, specs, calibration, normalization, partitions, args, device
    )
    summaries = {name: aggregate_runs(values) for name, values in runs.items()}
    write_json(args.output / "gru_development.json", summaries)
    write_csv(
        args.output / "gru_ranking.csv",
        [
            dict(
                name=name,
                **values["mean"],
                seed_std=values["seed_std"]["weighted_pearson"],
            )
            for name, values in sorted(
                summaries.items(),
                key=lambda item: item[1]["mean"]["weighted_pearson"],
                reverse=True,
            )
        ],
    )
    return chosen, summaries


def freeze_selection(conditions, summaries, args):
    """Persist all model choices before allowing final evaluation to begin."""
    winner = max(
        summaries, key=lambda name: summaries[name]["mean"]["weighted_pearson"]
    )
    selection = dict(
        winner=winner,
        pair=conditions["pair"],
        conditions=conditions,
        seeds=args.seeds,
        decision="All choices use development only; final evaluation is descriptive, never selection",
    )
    selection_path = args.output / "selection.json"
    if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
        raise ValueError(
            "A frozen final-evaluation selection already exists and differs"
        )
    write_json(selection_path, selection)
    return selection


def evaluate_final_conditions(selection, partitions, args, device):
    """Evaluate frozen conditions; reuse completed final results on resume."""
    final, moments = {}, {}
    with pq.ParquetFile(args.validation) as valid:
        for name, slots in selection["conditions"].items():
            values, stats = [], []
            for seed in args.seeds:
                directory = args.output / "grus" / name / f"seed_{seed}"
                if (directory / "final" / "metrics.json").exists():
                    metrics = json.loads(
                        (directory / "final" / "metrics.json").read_text()
                    )
                else:
                    model = load_gru(directory / "best.pt", device)
                    metrics = evaluate_model(
                        model,
                        valid,
                        partitions["evaluation"],
                        args,
                        device,
                        directory / "final",
                    )
                values.append(dict(seed=seed, slots=slots, final=metrics))
                stats.append(np.load(directory / "final" / "sequence_moments.npy"))
            final[name] = dict(**aggregate_runs(values, "final"), runs=values)
            moments[name] = np.stack(stats)
    return final, moments


def compare_final_conditions(conditions, moments, args):
    """Compare selected models on the same final sequences and seeds.

    Adaptive/fixed winners may use different spans. Pair/single differences
    include both feature changes and the pair's larger input parameter count.
    These are model comparisons, not isolated decay or feature ablations.
    """
    comparisons = {}

    def compare(candidate, baseline):
        comparisons[f"{candidate}_minus_{baseline}"] = paired_bootstrap(
            moments[candidate],
            moments[baseline],
            seed=args.seed,
            replicates=args.bootstrap_replicates,
        )

    singles = {name: slots[0] for name, slots in conditions.items() if len(slots) == 1}
    for name, spec in singles.items():
        compare("pair", name)
        if spec["adaptive"]:
            for fixed_name, fixed_spec in singles.items():
                if not fixed_spec["adaptive"]:
                    compare(name, fixed_name)
    return comparisons


def save_report(
    selection, probes, summaries, final, comparisons, partitions, calibration, args
):
    """Write the complete results and development rankings without selecting on final WP."""
    report = dict(
        stage="complete",
        selection=selection,
        probes=probes,
        development=summaries,
        final=final,
        comparisons=comparisons,
        partitions=partitions,
        calibration=calibration,
        limitations=[
            "The volatility estimator is an input-change proxy, not observed price-return volatility.",
            "No raw-only GRU baseline is trained; compare external baselines on the same evaluation sequences.",
            "The pair has more input parameters than single-span models; no drop-one controls are trained.",
            "Adaptive/fixed finalists can have different base spans, so their difference does not isolate adaptive decay.",
            "Prior use of these validation sequences is not erased by this experiment.",
            "Sequence bootstrap intervals condition on the chosen spans and fixed training seeds.",
        ],
    )
    write_json(args.output / "report.json", report)
    plot_results(probes, summaries, args.output / "timescales.png")
    print(
        f"Complete: {args.output / 'report.json'}; development-selected model: {selection['winner']}",
        flush=True,
    )
    return report


def run(args):
    """Run screening → GRU confirmation → frozen final evaluation."""
    device = trainer.configure_device(args.threads, args.device)
    partitions = prepare_experiment(args)
    print(
        f"Device: {device}; sequence counts: "
        + ", ".join(f"{key}={len(value)}" for key, value in partitions.items()),
        flush=True,
    )
    specs = [
        dict(span=span, adaptive=adaptive)
        for adaptive in (False, True)
        for span in args.spans
    ]

    probes, chosen, calibration, normalization = run_probe_stage(
        partitions, specs, args, device
    )
    if args.stage == "probe":
        print(
            f"Probe stage complete. GRU candidates: {', '.join(chosen)}. Resume with --stage all --resume.",
            flush=True,
        )
        return dict(stage="probe", probes=probes, shortlist=chosen)

    conditions, summaries = run_confirmation_stage(
        chosen,
        specs,
        calibration,
        normalization,
        partitions,
        args,
        device,
    )
    selection = freeze_selection(conditions, summaries, args)
    final, moments = evaluate_final_conditions(selection, partitions, args, device)
    comparisons = compare_final_conditions(conditions, moments, args)
    return save_report(
        selection, probes, summaries, final, comparisons, partitions, calibration, args
    )


def build_parser():
    """Define the CLI independently of argument validation and execution."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", type=Path, default=Path("datasets/train.parquet"))
    parser.add_argument(
        "--validation", type=Path, default=Path("datasets/valid.parquet")
    )
    parser.add_argument("--output", type=Path, default=Path("models/runs/timescales"))
    parser.add_argument(
        "--split-config",
        type=Path,
        help="predict_residual config.json with existing validation partitions",
    )
    parser.add_argument("--stage", choices=("probe", "confirm", "all"), default="all")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--spans", type=positive_int, nargs="+", default=[4, 16, 64, 256, 1024, 4096]
    )
    parser.add_argument("--volatility-span", type=positive_int, default=256)
    parser.add_argument(
        "--volatility-scaling", choices=("inverse", "direct"), default="inverse"
    )
    parser.add_argument(
        "--horizon-ratio-bounds", type=float, nargs=2, default=[0.25, 4.0]
    )
    parser.add_argument("--train-rows", type=positive_int, default=500_000)
    parser.add_argument(
        "--validation-rows",
        type=positive_int,
        default=100_000,
        help="per probe validation partition",
    )
    parser.add_argument(
        "--train-sequences",
        type=positive_int,
        help="optional shared training sequence cap",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="split, sampling, and bootstrap seed"
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43],
        help="GRU initialization seeds; first also used for probes",
    )
    parser.add_argument(
        "--top-k",
        type=positive_int,
        default=1,
        help="single-span finalists per decay family; total conditions = 2 * min(top_k, number of spans) + 1 pair",
    )
    parser.add_argument("--probe-epochs", type=positive_int, default=30)
    parser.add_argument("--probe-patience", type=positive_int, default=5)
    parser.add_argument("--probe-batch-size", type=positive_int, default=4096)
    parser.add_argument("--probe-learning-rate", type=float, default=0.001)
    parser.add_argument("--gru-epochs", type=positive_int, default=30)
    parser.add_argument("--gru-patience", type=positive_int, default=5)
    parser.add_argument("--gru-hidden-size", type=positive_int, default=128)
    parser.add_argument("--gru-batch-size", type=positive_int, default=128)
    parser.add_argument("--gru-learning-rate", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.001)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--inference-batch-size", type=positive_int, default=8)
    parser.add_argument(
        "--cache-batch-size",
        type=positive_int,
        default=32,
        help="sequence batch size for feature caching only; can change on resume",
    )
    parser.add_argument(
        "--cache-backend",
        choices=("torch", "numpy"),
        default="torch",
        help="Torch on the selected device, or NumPy on CPU; can change on resume",
    )
    parser.add_argument("--chunk-size", type=positive_int, default=256)
    parser.add_argument(
        "--position-boundaries",
        type=int,
        nargs="+",
        default=[WARMUP, 512, 2048, 8192, SEQUENCE_LENGTH],
    )
    parser.add_argument("--bootstrap-replicates", type=positive_int, default=1000)
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def validate_args(args, parser):
    """Canonicalize spans and reject invalid experiment settings."""
    args.spans = sorted(set(args.spans))
    if len(args.spans) < 2 or args.spans[0] < 2:
        parser.error(
            "Use at least two distinct --spans, each at least 2, for fast/slow comparison"
        )
    if len(set(args.seeds)) != len(args.seeds) or any(
        seed < 0 or seed >= 2**32 for seed in [args.seed, *args.seeds]
    ):
        parser.error("Seeds must be distinct initialization seeds in [0, 2**32)")
    for name in ("probe_learning_rate", "gru_learning_rate", "min_lr"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    for name in ("min_delta", "weight_decay"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not math.isfinite(args.dropout) or not 0 <= args.dropout < 1:
        parser.error("--dropout must be finite and in [0, 1)")
    if args.min_lr > args.gru_learning_rate:
        parser.error("--min-lr cannot exceed --gru-learning-rate")
    low, high = args.horizon_ratio_bounds
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= 1 <= high):
        parser.error("Horizon ratio bounds must satisfy 0 < lower <= 1 <= upper")
    boundaries = args.position_boundaries
    if (
        len(boundaries) < 2
        or boundaries[0] != WARMUP
        or boundaries[-1] != SEQUENCE_LENGTH
        or any(left >= right for left, right in zip(boundaries, boundaries[1:]))
    ):
        parser.error(
            "Position boundaries must increase strictly from WARMUP to SEQUENCE_LENGTH"
        )


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args, parser)
    run(args)


if __name__ == "__main__":
    main()
