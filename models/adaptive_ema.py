"""Shared volatility-adaptive EMA recurrence and training calibration."""

import math
from typing import NamedTuple

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

from utils import FEATURE_COLUMNS, N_FEATURES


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


def calibrate_adaptive_ema(dataset, groups=None, *, seed=42, volatility_span=256,
                           normalization_constants=None):
    """Fit a reference from at most 64 training sequences and 256 rows each.

    Sample within-sequence first differences, never across sequence boundaries.
    A local generator leaves training randomness untouched. No targets are read.
    """
    rng = np.random.default_rng(seed)
    raw, changes = [], []
    with pq.ParquetFile(dataset) as parquet:
        groups = list(range(parquet.num_row_groups)) if groups is None else list(groups)
        if not groups:
            raise ValueError("Adaptive EMA calibration requires training sequences")
        selected = sorted(rng.choice(groups, min(64, len(groups)), replace=False).tolist())
        for group in selected:
            table = parquet.read_row_group(group, columns=FEATURE_COLUMNS)
            values = np.column_stack([table[name].to_numpy() for name in FEATURE_COLUMNS])
            if len(values) < 2:
                raise ValueError("Adaptive EMA calibration needs at least two rows per sequence")
            steps = rng.choice(np.arange(1, len(values)), min(256, len(values) - 1), replace=False)
            raw.append(values[steps].astype(np.float64))
            changes.append(values[steps].astype(np.float64) - values[steps - 1])
    raw, changes = np.concatenate(raw), np.concatenate(changes)
    if not np.isfinite(changes).all():
        raise ValueError("Nonfinite training differences in adaptive EMA calibration")
    if normalization_constants is not None:
        mean, scale = normalization_constants
        scale = np.where(np.asarray(scale) > 0, scale, 1.0)
        raw = (raw - np.asarray(mean)) / scale
        changes = changes / scale
    normalization = fit_scaler(raw)
    reference = np.sqrt(np.square(changes / np.asarray(normalization["scale"])).mean())
    return dict(
        raw_mean=normalization["mean"], raw_scale=normalization["scale"],
        reference_volatility=max(float(reference), 1e-6), volatility_span=volatility_span,
        volatility_scaling="inverse", horizon_ratio_bounds=[0.25, 4.0],
        sampled_groups=selected, sampled_rows=len(raw),
    )

