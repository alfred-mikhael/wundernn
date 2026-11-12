"""Lag, update-age, local-standardization, and multiscale features."""

from typing import NamedTuple

import torch
from torch import nn

from models.feature_engineering.statistics import (
    EMAStatisticsState,
    exponential_moving_statistics,
    positive_offsets,
)
from utils import FEATURE_COLUMNS, N_FEATURES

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

    def __init__(self, *, log_ages=True, feature_columns=FEATURE_COLUMNS):
        self.log_ages = log_ages
        groups = {}
        for index, column in enumerate(feature_columns):
            if column.startswith("i"):
                groups.setdefault(column.rstrip("0123456789"), []).append(index)
        self.groups = tuple(groups.values())
        self.output_size = len(feature_columns) + 2 * len(self.groups)

    def __call__(self, features, state=None):
        previous = features[:, 0] if state is None else state.previous
        initial_ages = (
            features.new_zeros(features.shape[0], len(self.groups))
            if state is None
            else state.ages + 1
        )
        preceding = torch.cat((previous.unsqueeze(1), features[:, :-1]), dim=1)
        changes = features != preceding
        flags = torch.stack(
            [changes[..., indices].any(dim=-1) for indices in self.groups], dim=-1
        )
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
            torch.cat(
                (
                    features,
                    flags.to(features.dtype),
                    ages.log1p() if self.log_ages else ages,
                ),
                dim=-1,
            ),
            UpdateAgeState(features[:, -1], ages[:, -1]),
        )


class StalenessFeatures(UpdateAgeFeatures):
    """Append eight group-change flags and eight raw row counts since change.

    Groups are i0 p/v/dp/dv followed by i1 p/v/dp/dv. First-row flags and
    ages are zero; a change resets that group's age to zero. Auxiliary inputs
    remain in the original input block and do not define update groups.
    """

    def __init__(self, *, feature_columns=FEATURE_COLUMNS):
        super().__init__(log_ages=False, feature_columns=feature_columns)



class LagFeatures:
    """Append inputs at requested row lags, padding missing history with the first row."""

    def __init__(self, lags=(1,), *, feature_columns=FEATURE_COLUMNS):
        self.lags = positive_offsets(lags, "lags")
        self.output_size = len(feature_columns) * (1 + len(self.lags))

    def __call__(self, features, state=None):
        if not self.lags:
            return features, None
        length = max(self.lags)
        history = features[:, :1].expand(-1, length, -1) if state is None else state
        combined = torch.cat((history, features), dim=1)
        lagged = [
            combined[:, length - lag : length - lag + features.shape[1]]
            for lag in self.lags
        ]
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

    def __init__(self, spans=(64,), lags=(), *, feature_columns=FEATURE_COLUMNS):
        self.spans = positive_offsets(spans, "spans")
        self.lags = positive_offsets(lags, "lags")
        self.input_size = len(feature_columns)
        self.lag_features = LagFeatures(self.lags, feature_columns=feature_columns)
        self.output_size = self.lag_features.output_size + 2 * self.input_size * len(
            self.spans
        )

    def __call__(self, features, state=None):
        statistics = None if state is None else state.statistics
        lagged, lag_state = self.lag_features(
            features, None if state is None else state.lags
        )
        parts = [features]
        if self.spans:
            means, stds, statistics = exponential_moving_statistics(
                features, self.spans, statistics
            )
            parts.extend((means, stds))
        parts.append(lagged[..., self.input_size :])
        return torch.cat(parts, dim=-1), TemporalState(statistics, lag_state)


class LocalStandardFeatures(nn.Module):
    """Return raw inputs, locally standardized market inputs, and market EW stds.

    Only the 104 instrument channels are standardized. Current-row statistics
    are causal; means start at the first row and variances at zero. The scale
    floor is 1% of each channel's sampled training standard deviation (with
    the calibration's unit-scale fallback for constant channels).
    """

    market_size = N_FEATURES - 8
    output_size = N_FEATURES + 2 * market_size

    def __init__(self, calibration, span=64, *, feature_columns=FEATURE_COLUMNS):
        super().__init__()
        positive_offsets((span,), "span")
        if span < 2:
            raise ValueError("Local standardization span must be at least 2")
        self.span = span
        self.calibration = calibration
        scale = torch.tensor(calibration["raw_scale"], dtype=torch.float32)
        if (
            scale.shape != (N_FEATURES,)
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Expected finite positive training scales for every input")
        market_columns = [
            column for column in feature_columns if column.startswith("i")
        ]
        self.market_indices = [
            feature_columns.index(column) for column in market_columns
        ]
        self.market_size = len(market_columns)
        self.output_size = len(feature_columns) + 2 * self.market_size
        indices = [FEATURE_COLUMNS.index(column) for column in market_columns]
        self.register_buffer("scale_floor", 0.01 * scale[indices])

    def forward(self, features, state=None):
        market = features[..., self.market_indices]
        means, stds, state = exponential_moving_statistics(market, (self.span,), state)
        standardized = (market - means) / torch.maximum(stds, self.scale_floor)
        return torch.cat((features, standardized, stds), dim=-1), state


class SignedDifferencesState(NamedTuple):
    previous: torch.Tensor
    statistics: EMAStatisticsState

    def detach(self):
        return SignedDifferencesState(self.previous.detach(), self.statistics.detach())


class NormalizedSignedDifferences:
    """Append (x_t - x_(t-1)) / max(EW_std(x)_t, 1e-6) for all inputs.

    The denominator is the square root of the shared exponentially weighted
    variance of input levels, not of differences. alpha=2/(span+1); the
    current row participates in the variance update. Initialize means from
    the first row and variances to zero, with first-row differences zero.
    Process warm-up and carry both previous inputs and statistics between
    chunks. Passing state=None starts an independent sequence.
    """

    output_size = 2 * N_FEATURES

    def __init__(self, span=64, *, feature_columns=FEATURE_COLUMNS):
        positive_offsets((span,), "span")
        if span < 2:
            raise ValueError("Signed-differences volatility span must be at least 2")
        self.span = span
        self.input_size = len(feature_columns)
        self.output_size = 2 * self.input_size

    def __call__(self, features, state=None):
        if (
            features.ndim != 3
            or features.shape[-1] != self.input_size
            or features.shape[1] == 0
        ):
            raise ValueError(
                f"Expected nonempty features with shape [batch, steps, {self.input_size}]"
            )
        previous = features[:, 0] if state is None else state.previous
        preceding = torch.cat((previous.unsqueeze(1), features[:, :-1]), dim=1)
        _, stds, statistics = exponential_moving_statistics(
            features,
            (self.span,),
            None if state is None else state.statistics,
        )
        differences = (features - preceding) / stds.clamp_min(1e-6)
        return (
            torch.cat((features, differences), dim=-1),
            SignedDifferencesState(features[:, -1], statistics),
        )


class MultiscaleState(NamedTuple):
    mean: torch.Tensor
    variance: torch.Tensor
    updates: UpdateAgeState

    def detach(self):
        return MultiscaleState(
            self.mean.detach(),
            self.variance.detach(),
            self.updates.detach(),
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

    def __init__(self, *, feature_columns=FEATURE_COLUMNS):
        self.input_size = len(feature_columns)
        self.indices = [
            feature_columns.index(column)
            for column in self.columns
            if column in feature_columns
        ]
        self.update_features = UpdateAgeFeatures(feature_columns=feature_columns)
        self.output_size = self.update_features.output_size + 2 * len(
            self.indices
        ) * len(self.spans)

    def __call__(self, features, state=None):
        selected = features[..., self.indices]
        means, stds, statistics = exponential_moving_statistics(
            selected, self.spans, state
        )
        updates, update_state = self.update_features(
            features,
            None if state is None else state.updates,
        )
        return (
            torch.cat((features, means, stds, updates[..., self.input_size :]), dim=-1),
            MultiscaleState(statistics.mean, statistics.variance, update_state),
        )

