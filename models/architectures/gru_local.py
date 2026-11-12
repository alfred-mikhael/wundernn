"""GRU over causal standardized market inputs, with raw context at readout."""

import torch
from torch import nn
from torch.nn.functional import gelu

from models.architectures.gru import GRUFeatureState
from models.feature_engineering import LocalStandardFeatures
from utils import N_FEATURES, TARGET_COLUMNS


class LocalStandardGRURegressor(nn.Module):
    """Separate recurrent inputs from absolute scale and auxiliary context.

    GRU: 104 locally standardized market channels.
    Head: normalized hidden output + 112 raw inputs + 104 local stds.
    No target normalization or output rescaling is applied.
    """

    def __init__(
        self,
        hidden_size=128,
        num_layers=2,
        dropout=0.0,
        head_size=32,
        *,
        compute_features,
    ):
        super().__init__()
        if not isinstance(compute_features, LocalStandardFeatures):
            raise ValueError("gru_local requires LocalStandardFeatures")
        self.compute_features = compute_features
        width = compute_features.market_size
        self.gru = nn.GRU(width, hidden_size, num_layers, batch_first=True)
        self.layernorm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        if not isinstance(head_size, int) or isinstance(head_size, bool) or head_size < 1:
            raise ValueError("head_size must be a positive integer")
        self.head1 = nn.Linear(hidden_size + N_FEATURES + width, head_size)
        self.head2 = nn.Linear(head_size, len(TARGET_COLUMNS))

    def forward(self, features, hidden=None):
        if features.ndim != 3 or features.shape[-1] != N_FEATURES or features.shape[1] == 0:
            raise ValueError(f"Expected nonempty features with shape [batch, steps, {N_FEATURES}]")
        recurrent_state, feature_state = (None, None) if hidden is None else hidden
        augmented, feature_state = self.compute_features(features, feature_state)
        raw, standardized, stds = augmented.split(
            (N_FEATURES, self.compute_features.market_size, self.compute_features.market_size), dim=-1,
        )
        output, recurrent_state = self.gru(standardized, recurrent_state)
        combined = torch.cat((self.dropout(self.layernorm(output)), raw, stds), dim=-1)
        prediction = self.head2(gelu(self.head1(combined)))
        return prediction, GRUFeatureState(recurrent_state, feature_state)
