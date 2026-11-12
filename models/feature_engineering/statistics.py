"""Causal exponentially weighted statistics shared by feature transforms."""

from typing import NamedTuple

import torch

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


