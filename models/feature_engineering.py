"""Causal feature callbacks for GRURegressor.

Callbacks expose output_size and accept (features, state=None), returning
(augmented_features, next_state). Inputs default to all 112 columns; optional
feature_columns selects an ordered subset for instrument-specific callbacks.
State belongs to the caller, supports detach(), and resets with None at each
sequence boundary. All rows, including warm-up, must be processed in order.
"""

import math
from typing import NamedTuple

import torch
from torch import nn

from models.adaptive_ema import EMABank
from utils import FEATURE_COLUMNS, N_FEATURES


def normalization_tensors(constants=None):
    """Validate training statistics and use identity scales for constant inputs."""
    mean, std = (
        (torch.zeros(N_FEATURES), torch.ones(N_FEATURES))
        if constants is None
        else constants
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
    """Append x_t - EWMA_t for each span, ordered by span then input.

    Include the current row in every update. The legacy span argument and
    single-span state shape remain supported for existing callers.
    """

    output_size = 2 * N_FEATURES

    def __init__(self, span=None, *, spans=None, feature_columns=FEATURE_COLUMNS):
        if span is not None and spans is not None:
            raise ValueError("Specify span or spans, not both")
        self.spans = positive_offsets(
            (64 if span is None else span,) if spans is None else spans,
            "spans",
        )
        if not self.spans:
            raise ValueError("spans must not be empty")
        self.span = self.spans[0] if len(self.spans) == 1 else None
        self.output_size = len(feature_columns) * (1 + len(self.spans))

    def __call__(self, features, state=None):
        if len(self.spans) == 1:
            averages, state = exponential_moving_average(
                features, 2.0 / (self.span + 1), state
            )
            return torch.cat((features, features - averages), dim=-1), state
        expanded = features.unsqueeze(2).expand(-1, -1, len(self.spans), -1)
        alpha = features.new_tensor([2.0 / (span + 1) for span in self.spans]).view(
            1, -1, 1
        )
        averages, state = exponential_moving_average(expanded, alpha, state)
        deviations = (expanded - averages).flatten(start_dim=2)
        return torch.cat((features, deviations), dim=-1), state


class AdaptiveEMAFeatures(nn.Module):
    """Append deviations from a volatility-adaptive EMA in input units.

    Volatility is the EW RMS of training-standardized input differences,
    pooled across channels per sequence. The previous row's volatility sets
    the half-life multiplier to clip(reference / volatility, 0.25, 4).
    Calibration must be fitted on training data and is persisted in metadata.
    """

    def __init__(self, *, calibration, spans=(64,), feature_columns=FEATURE_COLUMNS):
        super().__init__()
        self.spans = positive_offsets(spans, "spans")
        if not self.spans:
            raise ValueError("spans must not be empty")
        if min(self.spans) < 2:
            raise ValueError("Adaptive EMA spans must be at least 2")
        mean, scale = normalization_tensors(
            (calibration["raw_mean"], calibration["raw_scale"])
        )
        reference = calibration["reference_volatility"]
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError("reference_volatility must be finite and positive")
        positive_offsets([calibration["volatility_span"]], "volatility_span")
        if calibration["volatility_scaling"] != "inverse" or list(
            calibration["horizon_ratio_bounds"]
        ) != [0.25, 4.0]:
            raise ValueError(
                "Adaptive EMA requires inverse scaling with bounds [0.25, 4]"
            )
        self.calibration = dict(
            calibration, raw_mean=mean.tolist(), raw_scale=scale.tolist()
        )
        indices = [FEATURE_COLUMNS.index(column) for column in feature_columns]
        branch_calibration = dict(
            self.calibration,
            raw_mean=mean[indices].tolist(),
            raw_scale=scale[indices].tolist(),
        )
        self.bank = EMABank(
            [dict(span=span, adaptive=True) for span in self.spans], branch_calibration
        )
        self.input_size = len(feature_columns)
        self.output_size = self.input_size * (1 + len(self.spans))

    def forward(self, features, state=None):
        if (
            features.ndim != 3
            or features.shape[-1] != self.input_size
            or features.shape[1] == 0
        ):
            raise ValueError(
                f"Expected nonempty features with shape [batch, steps, {self.input_size}]"
            )
        blocks, state = self.bank(features, state)
        deviations = (blocks[:, :, 1:] * self.bank.raw_scale).flatten(start_dim=2)
        return torch.cat((features, deviations), dim=-1), state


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

    def __init__(
        self,
        num_features=1024,
        min_half_life=1.0,
        max_half_life=4096.0,
        seed=42,
        *,
        feature_columns=FEATURE_COLUMNS,
    ):
        super().__init__()
        if (
            not isinstance(num_features, int)
            or isinstance(num_features, bool)
            or num_features < 1
        ):
            raise ValueError("num_features must be a positive integer")
        if (
            not math.isfinite(min_half_life)
            or not math.isfinite(max_half_life)
            or not 0 < min_half_life <= max_half_life
        ):
            raise ValueError(
                "EMA half-lives must be finite with 0 < minimum <= maximum"
            )
        self.output_size = num_features
        self.num_features = num_features
        self.min_half_life = float(min_half_life)
        self.max_half_life = float(max_half_life)
        self.seed = seed
        self.input_size = len(feature_columns)
        generator = torch.Generator().manual_seed(seed)
        logarithms = torch.empty(num_features).uniform_(
            math.log(min_half_life),
            math.log(max_half_life),
            generator=generator,
        )
        half_lives = logarithms.exp().clamp(min_half_life, max_half_life)
        projection = torch.randn(
            self.input_size, num_features, generator=generator
        ) / math.sqrt(self.input_size)
        self.register_buffer("projection", projection)
        self.register_buffer("half_lives", half_lives)
        self.register_buffer("alpha", -torch.expm1(-math.log(2.0) / half_lives))

    def forward(self, features, state=None):
        if (
            features.ndim != 3
            or features.shape[-1] != self.input_size
            or features.shape[1] == 0
        ):
            raise ValueError(
                f"Expected nonempty features with shape [batch, steps, {self.input_size}]"
            )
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


class EMAStatisticsState(NamedTuple):
    mean: torch.Tensor
    variance: torch.Tensor

    def detach(self):
        return EMAStatisticsState(self.mean.detach(), self.variance.detach())


def update_moving_variance(row, mean, variance, alpha, decay):
    """Advance independent EW statistics using the previous mean's deviation."""
    delta = row - mean
    mean = mean + alpha * delta
    variance = decay * (variance + alpha * delta.square())
    return mean, variance


def variance_standard_deviation(variance):
    """Take square roots with finite gradients at zero variance."""
    positive = variance > 0
    stds = torch.where(positive, variance, 1.0).sqrt()
    return torch.where(positive, stds, 0.0)


def exponential_moving_statistics(
    features, spans, state=None, *, return_means=True, alpha=None, decay=None,
):
    """Causal population EW means/stds, initialized with the first row and zero variance."""
    if alpha is None:
        alpha = features.new_tensor([2.0 / (span + 1) for span in spans]).view(1, -1, 1)
    if decay is None:
        decay = 1 - alpha
    mean = (
        features[:, 0].unsqueeze(1).expand(-1, len(spans), -1)
        if state is None
        else state.mean
    )
    variance = torch.zeros_like(mean) if state is None else state.variance
    means, variances = [], []
    for row in features.unbind(dim=1):
        mean, variance = update_moving_variance(
            row.unsqueeze(1), mean, variance, alpha, decay,
        )
        if return_means:
            means.append(mean)
        variances.append(variance)
    means = torch.stack(means, dim=1).flatten(start_dim=2) if return_means else None
    variances = torch.stack(variances, dim=1).flatten(start_dim=2)
    stds = variance_standard_deviation(variances)
    return means, stds, EMAStatisticsState(mean, variance)


def positive_offsets(values, name):
    """Validate an ordered collection of distinct positive row counts."""
    values = tuple(values)
    if any(
        not isinstance(value, int) or isinstance(value, bool) or value < 1
        for value in values
    ):
        raise ValueError(f"{name} must contain positive integers")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not contain duplicates")
    return values


class ExpectedMovingVarianceFeatures(EMAStatisticsState):
    """Single-row feature state, compatible with chunked EW statistics."""

    __slots__ = ()

    def detach(self):
        return ExpectedMovingVarianceFeatures(
            self.mean.detach(), self.variance.detach()
        )


def exponential_moving_variance(features, alpha, state=None, *, decay=None):
    """Return one row of variances [batch, 1, spans * channels] and its state.

    alpha may be flat or shaped [1, spans, 1]. State tensors have shape
    [batch, spans, channels]; they are never modified in place.
    """
    if features.ndim != 3 or features.shape[1] != 1:
        raise ValueError("Expected single-row features with shape [batch, 1, channels]")
    alpha = alpha.reshape(1, -1, 1)
    decay = 1 - alpha if decay is None else decay.reshape(1, -1, 1)
    mean = (
        features.expand(-1, alpha.shape[1], -1)
        if state is None
        else state.mean
    )
    variance = torch.zeros_like(mean) if state is None else state.variance
    mean, variance = update_moving_variance(features, mean, variance, alpha, decay)
    return (
        variance.flatten(start_dim=1).unsqueeze(1),
        ExpectedMovingVarianceFeatures(mean, variance),
    )


def single_row_ema_std_features(features, alpha, decay, state=None):
    """Keep the complete streaming feature calculation available for fusion."""
    variance, state = exponential_moving_variance(features, alpha, state, decay=decay)
    stds = variance_standard_deviation(variance)
    return torch.cat((features, stds), dim=-1), state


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


class EMAStdFeatures(nn.Module):
    """Append EW standard deviations with a direct single-row streaming path.

    Coefficients are cached buffers, rebuilt from spans when the input device
    or dtype changes. They are nonpersistent to preserve existing checkpoint
    keys. Chunked calls retain variance history only, using the same update.

    compile_streaming() opts into compiling the single-row path for this
    instance, specializing to fixed streaming shapes by default. It is a
    runtime setting, not saved in checkpoints; use an
    uncompiled instance for export. Warm up fresh and carried states before
    measuring latency. Default execution requires no compilation.
    """

    def __init__(self, spans=(64,), *, feature_columns=FEATURE_COLUMNS):
        super().__init__()
        self.spans = positive_offsets(spans, "spans")
        if not self.spans:
            raise ValueError("spans must not be empty")
        self.input_size = len(feature_columns)
        self.output_size = self.input_size * (1 + len(self.spans))
        self._rates = tuple(2.0 / (span + 1) for span in self.spans)
        alpha = torch.tensor(self._rates, dtype=torch.float32).view(1, -1, 1)
        self.register_buffer("alpha", alpha, persistent=False)
        self.register_buffer("decay", 1 - alpha, persistent=False)
        self._coefficient_key = (alpha.device, alpha.dtype)
        self._streaming_step = single_row_ema_std_features

    def compile_streaming(self, **options):
        """Compile once on request; options are forwarded to torch.compile."""
        options.setdefault("fullgraph", True)
        options.setdefault("dynamic", False)
        self._streaming_step = torch.compile(
            single_row_ema_std_features, **options,
        )
        return self

    def forward(self, features, state=None):
        if features.ndim != 3 or features.shape[1] == 0:
            raise ValueError(
                "Expected nonempty features with shape [batch, steps, channels]"
            )
        key = (features.device, features.dtype)
        if key != self._coefficient_key:
            self.alpha = features.new_tensor(self._rates).view(1, -1, 1)
            self.decay = 1 - self.alpha
            self._coefficient_key = key
        if features.shape[1] == 1:
            return self._streaming_step(features, self.alpha, self.decay, state)
        _, stds, state = exponential_moving_statistics(
            features, self.spans, state, return_means=False,
            alpha=self.alpha, decay=self.decay,
        )
        return torch.cat((features, stds), dim=-1), state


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


class CombinedFeatureState(tuple):
    """Independent callback states with the trainer's detach interface."""

    def detach(self):
        return CombinedFeatureState(
            None if state is None else state.detach() for state in self
        )


class CombinedFeatures(nn.Module):
    """Apply callbacks to the same inputs, retaining original inputs once.

    Components are ordered dictionaries with name and parameters entries.
    random_ema returns projections only; other callbacks prefix their outputs
    with the original inputs. Overlapping engineered statistics are retained.
    """

    def __init__(self, components, *, feature_columns=FEATURE_COLUMNS):
        super().__init__()
        self.components = components
        self.callbacks = []
        self.input_size = len(feature_columns)
        self.output_size = self.input_size
        for index, component in enumerate(components):
            name = component["name"]
            if name == "combined":
                raise ValueError("Nested combined features are not supported")
            callback = FEATURE_CALLBACKS[name](
                **component.get("parameters", {}), feature_columns=feature_columns
            )
            if isinstance(callback, nn.Module):
                self.add_module(f"component_{index}", callback)
            self.callbacks.append(callback)
            self.output_size += callback.output_size - (
                0 if name == "random_ema" else self.input_size
            )

    def forward(self, features, state=None):
        states = [None] * len(self.callbacks) if state is None else state
        if len(states) != len(self.callbacks):
            raise ValueError("Expected one state per feature callback")
        outputs, next_states = [features], []
        for component, callback, previous in zip(
            self.components, self.callbacks, states
        ):
            output, next_state = callback(features, previous)
            outputs.append(
                output
                if component["name"] == "random_ema"
                else output[..., self.input_size :]
            )
            next_states.append(next_state)
        return torch.cat(outputs, dim=-1), CombinedFeatureState(next_states)


FEATURE_CALLBACKS = {
    "signed_differences": NormalizedSignedDifferences,
    "staleness": StalenessFeatures,
    "local_standard": LocalStandardFeatures,
    "adaptive_ema": AdaptiveEMAFeatures,
    "combined": CombinedFeatures,
    "ema_std": EMAStdFeatures,
    "lags": LagFeatures,
    "temporal": TemporalFeatures,
    "ewma": EWMAFeatures,
    "random_ema": RandomEMAFeatures,
    "update_age": UpdateAgeFeatures,
    "multiscale": MultiscaleFeatures,
}
