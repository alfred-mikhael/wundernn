"""Independent instrument GRUs with a joint nonlinear regression head."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn.functional import gelu

from models.architectures.gru import GRUFeatureState
from models.feature_engineering import normalization_tensors
from utils import FEATURE_COLUMNS, N_FEATURES, TARGET_COLUMNS

BRANCH_COLUMNS = tuple(
    tuple(
        column
        for column in FEATURE_COLUMNS
        if column.startswith((f"i{instrument}_", "a"))
    )
    for instrument in range(2)
)


class SplitGRUState(NamedTuple):
    i0: GRUFeatureState
    i1: GRUFeatureState

    def detach(self):
        return SplitGRUState(self.i0.detach(), self.i1.detach())


class InstrumentGRU(nn.Module):
    """Encode one instrument and auxiliary inputs, retaining its input skip."""

    def __init__(self, input_size, hidden_size, num_layers, dropout, compute_features):
        super().__init__()
        self.compute_features = compute_features
        if compute_features is not None:
            input_size = getattr(compute_features, "output_size", None)
            if (
                not callable(compute_features)
                or not isinstance(input_size, int)
                or isinstance(input_size, bool)
                or input_size < 1
            ):
                raise ValueError(
                    "compute_features must be callable with a positive integer output_size"
                )
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        self.layernorm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, state=None):
        hidden, feature_state = (None, None) if state is None else state
        if self.compute_features is not None:
            expected = (*features.shape[:2], self.gru.input_size)
            features, feature_state = self.compute_features(features, feature_state)
            if features.shape != expected:
                raise ValueError(
                    f"Feature callback must return features with shape {expected}"
                )
        output, hidden = self.gru(features, hidden)
        output = self.dropout(self.layernorm(output))
        return output, features, GRUFeatureState(hidden, feature_state)


class SplitGRURegressor(nn.Module):
    """Run i0+a and i1+a through separate feature callbacks and GRUs.

    hidden_size and num_layers apply to each GRU; their weights are independent.
    The 32-unit GELU head receives both normalized GRU outputs followed by both
    augmented input skips, including auxiliary features in each skip. Predict
    both targets at every row. Input normalization precedes splitting.

    compute_features is None or a pair of callbacks for BRANCH_COLUMNS, each
    exposing output_size. The model factory constructs these from identical
    feature settings. Each branch owns its feature and recurrent state; None
    resets both branches, and SplitGRUState.detach supports chunked training.
    """

    def __init__(
        self,
        hidden_size=128,
        num_layers=2,
        dropout=0.0,
        head_size=64,
        *,
        normalization_constants=None,
        compute_features=None,
    ):
        super().__init__()
        mean, scale = normalization_tensors(normalization_constants)
        self.register_buffer("feature_mean", mean)
        self.register_buffer("feature_scale", scale)
        callbacks = (None, None) if compute_features is None else compute_features
        if not isinstance(callbacks, (tuple, list)) or len(callbacks) != 2:
            raise ValueError(
                "compute_features must contain one callback per instrument"
            )
        self.branches = nn.ModuleList(
            [
                InstrumentGRU(len(columns), hidden_size, num_layers, dropout, callback)
                for columns, callback in zip(BRANCH_COLUMNS, callbacks)
            ]
        )
        self.indices = tuple(
            tuple(FEATURE_COLUMNS.index(column) for column in columns)
            for columns in BRANCH_COLUMNS
        )
        input_size = sum(branch.gru.input_size for branch in self.branches)
        if not isinstance(head_size, int) or isinstance(head_size, bool) or head_size < 1:
            raise ValueError("head_size must be a positive integer")
        self.head1 = nn.Linear(2 * hidden_size + input_size, head_size)
        self.head2 = nn.Linear(head_size, len(TARGET_COLUMNS))

    def forward(self, features, hidden=None):
        if (
            features.ndim != 3
            or features.shape[-1] != N_FEATURES
            or features.shape[1] == 0
        ):
            raise ValueError(
                f"Expected nonempty features with shape [batch, steps, {N_FEATURES}]"
            )
        features = (features - self.feature_mean) / self.feature_scale
        states = (None, None) if hidden is None else hidden
        if len(states) != 2:
            raise ValueError("Expected one recurrent and feature state per instrument")
        outputs, skips, next_states = [], [], []
        for branch, indices, state in zip(self.branches, self.indices, states):
            output, skip, next_state = branch(features[..., indices], state)
            outputs.append(output)
            skips.append(skip)
            next_states.append(next_state)
        combined = torch.cat((*outputs, *skips), dim=-1)
        return self.head2(gelu(self.head1(combined))), SplitGRUState(*next_states)
