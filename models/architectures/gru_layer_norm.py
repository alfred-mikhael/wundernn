"""Causal GRU with interlayer normalization and a linear regression head."""

import torch
from torch import nn

from utils import N_FEATURES, TARGET_COLUMNS


class LayerNormGRURegressor(nn.Module):
    """Feed raw inputs through stacked GRUs, normalizing between layers.

    ``forward(features, hidden=None)`` returns predictions of shape
    [batch, steps, targets] and a tensor state [num_layers, batch, hidden_size].
    Pass None to reset a sequence or detach the state between training chunks.
    With one recurrent layer, there are no interlayer normalizations.
    """

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0):
        super().__init__()
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.grus = nn.ModuleList(
            [
                nn.GRU(
                    N_FEATURES if index == 0 else hidden_size,
                    hidden_size,
                    batch_first=True,
                )
                for index in range(num_layers)
            ]
        )
        self.layer_norms = nn.ModuleList(
            [nn.LayerNorm(hidden_size) for _ in range(num_layers)]
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, len(TARGET_COLUMNS))

    def forward(self, features, hidden=None):
        if (
            features.ndim != 3
            or features.shape[-1] != N_FEATURES
            or features.shape[1] == 0
        ):
            raise ValueError(
                f"Expected nonempty features with shape [batch, steps, {N_FEATURES}]"
            )
        expected_state = (self.num_layers, features.shape[0], self.hidden_size)
        if hidden is not None and hidden.shape != expected_state:
            raise ValueError(f"Expected hidden state with shape {expected_state}")
        output, states = features, []
        for index, gru in enumerate(self.grus):
            state = None if hidden is None else hidden[index : index + 1]
            output, state = gru(output, state)
            output = self.dropout(output)
            states.append(state)
            if index <= len(self.layer_norms):
                output = self.layer_norms[index](output)
        return self.head(output), torch.cat(states, dim=0)
