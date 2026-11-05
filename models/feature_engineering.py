"""Causal feature callbacks for GRURegressor.

Callbacks expose output_size and accept (features, state=None), returning
(augmented_features, next_state). Features have shape [batch, steps, 112].
State belongs to the caller, supports detach(), and resets with None at each
sequence boundary. All rows, including warm-up, must be processed in order.
"""

from typing import NamedTuple

import torch

from utils import FEATURE_COLUMNS, N_FEATURES


class EWMAFeatures:
    """Append x_t - EWMA_t for all inputs, including x_t in the update."""

    output_size = 2 * N_FEATURES

    def __init__(self, span=64):
        if not isinstance(span, int) or span < 1:
            raise ValueError("EWMA span must be a positive integer")
        self.span = span

    def __call__(self, features, state=None):
        average = features[:, 0] if state is None else state
        deviations = []
        alpha = 2.0 / (self.span + 1)
        for row in features.unbind(dim=1):
            average = average + alpha * (row - average)
            deviations.append(row - average)
        return torch.cat((features, torch.stack(deviations, dim=1)), dim=-1), average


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
        alpha = features.new_tensor([2.0 / (span + 1) for span in self.spans])
        alpha = alpha.view(1, -1, 1)
        if state is None:
            mean = selected[:, 0].unsqueeze(1).expand(-1, len(self.spans), -1)
            variance = torch.zeros_like(mean)
        else:
            mean, variance = state.mean, state.variance

        means, variances = [], []
        for row in selected.unbind(dim=1):
            delta = row.unsqueeze(1) - mean
            mean = mean + alpha * delta
            variance = (1 - alpha) * (variance + alpha * delta.square())
            means.append(mean)
            variances.append(variance)

        means = torch.stack(means, dim=1).flatten(start_dim=2)
        variances = torch.stack(variances, dim=1).flatten(start_dim=2)
        # Avoid sqrt's infinite derivative at zero, retaining exact zero std.
        positive = variances > 0
        stds = torch.where(positive, variances, 1.0).sqrt()
        stds = torch.where(positive, stds, 0.0)
        updates, update_state = self.update_features(
            features, None if state is None else state.updates,
        )
        return (
            torch.cat((features, means, stds, updates[..., N_FEATURES:]), dim=-1),
            MultiscaleState(mean, variance, update_state),
        )


FEATURE_CALLBACKS = {
    "ewma": EWMAFeatures,
    "update_age": UpdateAgeFeatures,
    "multiscale": MultiscaleFeatures,
}
