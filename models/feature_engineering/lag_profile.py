"""Volatility and level features selected from the training lag analysis."""

import math
from typing import NamedTuple

import torch
from torch import nn

from models.feature_engineering.statistics import (
    positive_offsets,
    update_moving_variance,
    variance_standard_deviation,
)
from utils import FEATURE_COLUMNS


# Union of top20_feature_lag_pairs.csv (23 inputs), then the seven remaining
# inputs most frequently ranked in top3_features_per_lag.csv at lags >= 64.
LAG_PROFILE_COLUMNS = (
    "i0_p3", "i0_p0", "i0_p7", "i0_p8", "i0_p10", "i0_p18",
    "i0_p6", "i0_p13", "i0_v21", "i0_p1", "i0_p2", "i0_p16",
    "i0_p9", "i0_p14", "i0_p11", "i0_p15", "i0_p21", "i0_v4",
    "i0_p19", "i0_v0", "i0_p20", "i0_p12", "i0_p4", "i0_v13",
    "i1_v4", "i0_v7", "i1_v17", "i0_v9", "i0_v3", "i0_v17",
)


class AdjustedEWStatisticsState(NamedTuple):
    """Population moments and weight totals carried across sequence chunks."""

    mean: torch.Tensor
    variance: torch.Tensor
    weight_sum: torch.Tensor
    squared_weight_sum: torch.Tensor

    def detach(self):
        return AdjustedEWStatisticsState(*(value.detach() for value in self))


def adjusted_weight_schedule(features, spans, state):
    """Compute a chunk's weight totals analytically, without a timestep loop."""
    decay = features.new_tensor([1 - 2.0 / (span + 1) for span in spans]).view(1, -1, 1)
    steps = torch.arange(1, features.shape[1] + 1, device=features.device,
                         dtype=features.dtype).view(-1, 1, 1)
    log_decay = decay.log()
    powers = steps * log_decay
    weights = -powers.expm1() / -log_decay.expm1()
    squared_weights = -(2 * powers).expm1() / -(2 * log_decay).expm1()
    if state is not None:
        weights = weights + powers.exp() * state.weight_sum
        squared_weights = squared_weights + (2 * powers).exp() * state.squared_weight_sum
    return weights, squared_weights


_update_adjusted_moments = torch.jit.script(update_moving_variance)


@torch.jit.script
def adjusted_moment_scan(features: torch.Tensor, mean: torch.Tensor,
                         variance: torch.Tensor, rates: torch.Tensor,
                         mean_index: int):
    """Run the stable central-moment recurrence without Python dispatch per row."""
    means, variances = [], []
    retention = 1 - rates
    for index in range(features.size(1)):
        mean, variance = _update_adjusted_moments(
            features[:, index].unsqueeze(1), mean, variance,
            rates[index], retention[index],
        )
        variances.append(variance)
        if mean_index < 0:
            means.append(mean)
        else:
            means.append(mean[:, mean_index:mean_index + 1].clone())
    return torch.stack(means, dim=1), torch.stack(variances, dim=1), mean, variance


def adjusted_exponential_moving_statistics(features, spans, state=None, *, mean_index=-1):
    """Normalize observed EW weights and return bias-corrected standard deviations.

    Each new row has weight 1; old weights decay by 1 - 2/(span + 1).
    Store population variance, correcting only the output by
    1 - sum(w**2)/sum(w)**2. A single observation returns std zero.
    mean_index selects one mean history; -1 retains all for compatibility.
    Weight schedules and output corrections are vectorized across the chunk.
    """
    weights, squared_weights = adjusted_weight_schedule(features, spans, state)
    if state is None:
        mean = features[:, 0].unsqueeze(1).expand(-1, len(spans), -1)
        variance = torch.zeros_like(mean)
    else:
        mean, variance = state.mean, state.variance
    means, variances, mean, variance = adjusted_moment_scan(
        features, mean, variance, weights.reciprocal(), mean_index,
    )
    correction = 1 - squared_weights / weights.square()
    valid = correction > 0
    denominator = torch.where(valid, correction, 1.0)
    variances = torch.where(valid, variances / denominator, 0.0)
    stds = variance_standard_deviation(variances.flatten(start_dim=2))
    state = AdjustedEWStatisticsState(
        mean, variance, weights[-1:].clone(), squared_weights[-1:].clone(),
    )
    return means.flatten(start_dim=2), stds, state


class LagProfileFeatures(nn.Module):
    """Append EW stds for all spans, log std ratio, and slow standardized level.

    Std blocks follow supplied span order, then selected_columns order. The
    ratio uses the shortest/longest spans; level uses the longest span.
    All raw inputs are retained once.
    EW weights are normalized over observed rows, and variance receives the
    weighted sample correction before taking its square root. Statistics
    include the current row and reset when state=None. The first row has zero
    std and level. Clamp stds only for division and logarithms; constant
    histories produce zero engineered values.

    Defaults of 16/256 rows are short/slow modeling choices within the analyzed
    0..512 lag range, not fitted optimal spans. Selection uses training data
    only; the lag correlations do not establish transformed-feature utility.
    """

    def __init__(self, spans=(16, 256), selected_columns=LAG_PROFILE_COLUMNS,
                 epsilon=1e-6, *, feature_columns=FEATURE_COLUMNS):
        super().__init__()
        self.spans = positive_offsets(spans, "spans")
        if len(self.spans) < 2 or min(self.spans) < 2:
            raise ValueError("spans must contain at least two distinct spans >= 2")
        self.short_index = self.spans.index(min(self.spans))
        self.slow_index = self.spans.index(max(self.spans))
        self.selected_columns = tuple(selected_columns)
        if not 1 <= len(self.selected_columns) <= 30:
            raise ValueError("Select between 1 and 30 input features")
        if len(set(self.selected_columns)) != len(self.selected_columns):
            raise ValueError("selected_columns must not contain duplicates")
        missing = set(self.selected_columns) - set(feature_columns)
        if missing:
            raise ValueError(f"Selected features missing from input: {sorted(missing)}")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        self.epsilon = epsilon
        self.indices = tuple(feature_columns.index(name) for name in self.selected_columns)
        self.input_size = len(feature_columns)
        self.output_size = self.input_size + (len(self.spans) + 2) * len(self.indices)

    def forward(self, features, state=None):
        if features.ndim != 3 or features.shape[1] == 0 or features.shape[2] != self.input_size:
            raise ValueError(f"Expected nonempty features [batch, steps, {self.input_size}]")
        selected = features[..., list(self.indices)]
        slow_mean, stds, state = adjusted_exponential_moving_statistics(
            selected, self.spans, state, mean_index=self.slow_index,
        )
        std_blocks = stds.chunk(len(self.spans), dim=-1)
        short_std, slow_std = std_blocks[self.short_index], std_blocks[self.slow_index]
        floor = max(self.epsilon, torch.finfo(features.dtype).tiny)
        safe_slow_std = slow_std.clamp_min(floor)
        relative_volatility = short_std.clamp_min(floor).log() - safe_slow_std.log()
        slow_level = (selected - slow_mean) / safe_slow_std
        return torch.cat((features, stds, relative_volatility, slow_level), dim=-1), state
