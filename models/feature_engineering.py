"""Causal feature callbacks for GRURegressor.

Callbacks expose output_size and accept (features, state=None), returning
(augmented_features, next_state). Features have shape [batch, steps, 112].
State belongs to the caller, supports detach(), and resets with None at each
sequence boundary. All rows, including warm-up, must be processed in order.
"""

import math
from typing import NamedTuple

import torch
from torch import nn

from utils import FEATURE_COLUMNS, N_FEATURES


def normalization_tensors(constants=None):
    """Validate training statistics and use identity scales for constant inputs."""
    mean, std = (
        (torch.zeros(N_FEATURES), torch.ones(N_FEATURES))
        if constants is None else constants
    )
    mean = torch.as_tensor(mean, dtype=torch.float32).detach().clone()
    std = torch.as_tensor(std, dtype=torch.float32).detach().clone()
    if mean.shape != (N_FEATURES,) or std.shape != (N_FEATURES,):
        raise ValueError(f"Normalization constants must have shape ({N_FEATURES},)")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("Normalization constants must be finite")
    if (std < 0).any():
        raise ValueError("Standard deviations must be nonnegative")
    return mean, torch.where(std > 0, std, 1.0)


def exponential_moving_average(features, alpha, state=None):
    """Return causal EMA values and final state, initializing from the first row."""
    average = features[:, 0] if state is None else state
    values = []
    for row in features.unbind(dim=1):
        average = average + alpha * (row - average)
        values.append(average)
    return torch.stack(values, dim=1), average


class EWMAFeatures:
    """Append x_t - EWMA_t for all inputs, including x_t in the update."""

    output_size = 2 * N_FEATURES

    def __init__(self, span=64):
        if not isinstance(span, int) or span < 1:
            raise ValueError("EWMA span must be a positive integer")
        self.span = span

    def __call__(self, features, state=None):
        averages, state = exponential_moving_average(features, 2.0 / (self.span + 1), state)
        return torch.cat((features, features - averages), dim=-1), state


class RandomEMAFeatures(nn.Module):
    """Fixed Gaussian projections, each smoothed at its own random half-life.

    By default, project 112 inputs into 1,024 channels with independent
    N(0, 1/112) weights and sample half-lives log-uniformly from 1 to 4,096
    rows. Return only the EMA values, without appending raw inputs or taking
    deviations. This callback does not normalize inputs. Projection weights,
    half-lives, and update rates are frozen buffers included in checkpoints.

    Initialize every average from the first projected row; include the current
    row in every update. Pass None at sequence boundaries and carry the returned
    tensor across chunks, including warm-up. Sampling uses a local generator.
    """

    def __init__(self, num_features=1024, min_half_life=1.0, max_half_life=4096.0, seed=42):
        super().__init__()
        if not isinstance(num_features, int) or isinstance(num_features, bool) or num_features < 1:
            raise ValueError("num_features must be a positive integer")
        if (not math.isfinite(min_half_life) or not math.isfinite(max_half_life)
                or not 0 < min_half_life <= max_half_life):
            raise ValueError("EMA half-lives must be finite with 0 < minimum <= maximum")
        self.output_size = num_features
        self.num_features = num_features
        self.min_half_life = float(min_half_life)
        self.max_half_life = float(max_half_life)
        self.seed = seed
        generator = torch.Generator().manual_seed(seed)
        logarithms = torch.empty(num_features).uniform_(
            math.log(min_half_life), math.log(max_half_life), generator=generator,
        )
        half_lives = logarithms.exp().clamp(min_half_life, max_half_life)
        projection = torch.randn(N_FEATURES, num_features, generator=generator) / math.sqrt(N_FEATURES)
        self.register_buffer("projection", projection)
        self.register_buffer("half_lives", half_lives)
        self.register_buffer("alpha", -torch.expm1(-math.log(2.0) / half_lives))

    def forward(self, features, state=None):
        if features.ndim != 3 or features.shape[-1] != N_FEATURES or features.shape[1] == 0:
            raise ValueError(f"Expected nonempty features with shape [batch, steps, {N_FEATURES}]")
        expected = (features.shape[0], self.output_size)
        if state is not None and state.shape != expected:
            raise ValueError(f"Expected EMA state with shape {expected}")
        return exponential_moving_average(features @ self.projection, self.alpha, state)


class UpdateAgeState(NamedTuple):
    previous: torch.Tensor
    ages: torch.Tensor

    def detach(self):
        return UpdateAgeState(self.previous.detach(), self.ages.detach())


class UpdateAgeFeatures:
    """Append eight update flags, then eight log1p row ages.

    Groups follow input order: i0 p/v/dp/dv, then i1 p/v/dp/dv. A group
    updates when any component differs from the preceding row. Flags and
    ages start at zero on the first row; an update resets its age to zero.
    Additional columns a0 through a7 are retained but do not define groups.
    """

    output_size = N_FEATURES + 16

    def __call__(self, features, state=None):
        previous = features[:, 0] if state is None else state.previous
        initial_ages = (
            features.new_zeros(features.shape[0], 8)
            if state is None else state.ages + 1
        )
        preceding = torch.cat((previous.unsqueeze(1), features[:, :-1]), dim=1)
        changes = (features != preceding)[..., :104]
        flags = torch.stack([
            group.any(dim=-1)
            for group in changes.split((22, 22, 4, 4, 22, 22, 4, 4), dim=-1)
        ], dim=-1)
        if features.shape[1] == 1:
            ages = torch.where(flags, 0.0, initial_ages.unsqueeze(1))
        else:
            positions = torch.arange(
                features.shape[1], device=features.device, dtype=features.dtype
            ).view(1, -1, 1)
            # Negative positions carry the last update from the previous chunk.
            last_updates = torch.where(flags, positions, -initial_ages.unsqueeze(1))
            ages = positions - last_updates.cummax(dim=1).values
        return (
            torch.cat((features, flags.to(features.dtype), ages.log1p()), dim=-1),
            UpdateAgeState(features[:, -1], ages[:, -1]),
        )


class EMAStatisticsState(NamedTuple):
    mean: torch.Tensor
    variance: torch.Tensor

    def detach(self):
        return EMAStatisticsState(self.mean.detach(), self.variance.detach())


def exponential_moving_statistics(features, spans, state=None):
    """Causal population EW means/stds, initialized with the first row and zero variance."""
    alpha = features.new_tensor([2.0 / (span + 1) for span in spans]).view(1, -1, 1)
    mean = features[:, 0].unsqueeze(1).expand(-1, len(spans), -1) if state is None else state.mean
    variance = torch.zeros_like(mean) if state is None else state.variance
    means, variances = [], []
    for row in features.unbind(dim=1):
        delta = row.unsqueeze(1) - mean
        mean = mean + alpha * delta
        variance = (1 - alpha) * (variance + alpha * delta.square())
        means.append(mean)
        variances.append(variance)
    means = torch.stack(means, dim=1).flatten(start_dim=2)
    variances = torch.stack(variances, dim=1).flatten(start_dim=2)
    positive = variances > 0
    stds = torch.where(positive, variances, 1.0).sqrt()
    stds = torch.where(positive, stds, 0.0)
    return means, stds, EMAStatisticsState(mean, variance)


def positive_offsets(values, name):
    """Validate an ordered collection of distinct positive row counts."""
    values = tuple(values)
    if any(not isinstance(value, int) or isinstance(value, bool) or value < 1 for value in values):
        raise ValueError(f"{name} must contain positive integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates")
    return values


class LagFeatures:
    """Append inputs at requested row lags, padding missing history with the first row."""

    def __init__(self, lags=(1,)):
        self.lags = positive_offsets(lags, "lags")
        self.output_size = N_FEATURES * (1 + len(self.lags))

    def __call__(self, features, state=None):
        if not self.lags:
            return features, None
        length = max(self.lags)
        history = features[:, :1].expand(-1, length, -1) if state is None else state
        combined = torch.cat((history, features), dim=1)
        lagged = [combined[:, length - lag:length - lag + features.shape[1]] for lag in self.lags]
        return torch.cat((features, *lagged), dim=-1), combined[:, -length:].clone()


class TemporalState(NamedTuple):
    statistics: EMAStatisticsState | None
    lags: torch.Tensor | None

    def detach(self):
        return TemporalState(
            None if self.statistics is None else self.statistics.detach(),
            None if self.lags is None else self.lags.detach(),
        )


class TemporalFeatures:
    """Append all-input EW means, EW stds, and row lags, in that order.

    Spans use alpha=2/(span+1), include the current row, and count warm-up rows.
    Statistics are ordered by span then input channel. Set spans=() for lags
    only, or lags=() for statistics only. State resets at each sequence boundary.
    """

    def __init__(self, spans=(64,), lags=()):
        self.spans = positive_offsets(spans, "spans")
        self.lags = positive_offsets(lags, "lags")
        self.lag_features = LagFeatures(self.lags)
        self.output_size = self.lag_features.output_size + 2 * N_FEATURES * len(self.spans)

    def __call__(self, features, state=None):
        statistics = None if state is None else state.statistics
        lagged, lag_state = self.lag_features(features, None if state is None else state.lags)
        parts = [features]
        if self.spans:
            means, stds, statistics = exponential_moving_statistics(features, self.spans, statistics)
            parts.extend((means, stds))
        parts.append(lagged[..., N_FEATURES:])
        return torch.cat(parts, dim=-1), TemporalState(statistics, lag_state)


class EMAStdFeatures:
    """Append exponentially weighted standard deviations of every input."""

    def __init__(self, spans=(64,)):
        self.spans = positive_offsets(spans, "spans")
        if not self.spans:
            raise ValueError("spans must not be empty")
        self.output_size = N_FEATURES * (1 + len(self.spans))

    def __call__(self, features, state=None):
        _, stds, state = exponential_moving_statistics(features, self.spans, state)
        return torch.cat((features, stds), dim=-1), state


class MultiscaleState(NamedTuple):
    mean: torch.Tensor
    variance: torch.Tensor
    updates: UpdateAgeState

    def detach(self):
        return MultiscaleState(
            self.mean.detach(), self.variance.detach(), self.updates.detach(),
        )


class MultiscaleFeatures:
    """Append selected EWMA means/stds and the existing group update features.

    Select two channels from each p/v/dp/dv family in both instruments;
    channel numbers do not imply book depth. Spans 8, 64 and 256 count rows,
    including unchanged rows and warm-up. alpha = 2 / (span + 1).

    For each selected channel and span, initialize mean from the first row
    and variance to zero, then update with the current row:
        delta = x - mean
        mean = mean + alpha * delta
        variance = (1 - alpha) * (variance + alpha * delta**2)
    The standard deviation is sqrt(variance): a population EW dispersion
    about the moving mean, without an unbiased-sample correction.

    Output order: 112 raw inputs, 48 means (span then channel), 48 standard
    deviations in the same order, eight update flags, eight log1p ages.
    GRURegressor applies optional normalization before this callback.
    All statistics are causal and reset when state is None.
    """

    columns = tuple(
        f"i{instrument}_{group}{channel}"
        for instrument in range(2)
        for group in ("p", "v", "dp", "dv")
        for channel in range(2)
    )
    spans = (8, 64, 256)
    output_size = UpdateAgeFeatures.output_size + 2 * len(columns) * len(spans)

    def __init__(self):
        self.indices = [FEATURE_COLUMNS.index(column) for column in self.columns]
        self.update_features = UpdateAgeFeatures()

    def __call__(self, features, state=None):
        selected = features[..., self.indices]
        means, stds, statistics = exponential_moving_statistics(selected, self.spans, state)
        updates, update_state = self.update_features(
            features, None if state is None else state.updates,
        )
        return (
            torch.cat((features, means, stds, updates[..., N_FEATURES:]), dim=-1),
            MultiscaleState(statistics.mean, statistics.variance, update_state),
        )


FEATURE_CALLBACKS = {
    "ema_std": EMAStdFeatures,
    "lags": LagFeatures,
    "temporal": TemporalFeatures,
    "ewma": EWMAFeatures,
    "random_ema": RandomEMAFeatures,
    "update_age": UpdateAgeFeatures,
    "multiscale": MultiscaleFeatures,
}
