"""One-layer GRU with six causal span-32 EWMA deviation inputs.

Pass the returned state into the next chunk, including during warm-up. Pass
None at the start of each independent sequence. Inputs retain the standard
112-feature order; the six deviations are computed inside the model.
"""

from typing import NamedTuple

import torch
from torch import nn

from utils import FEATURE_COLUMNS, N_FEATURES, TARGET_COLUMNS

EWMA_FEATURES = ("i0_p1", "i0_dp0", "i1_p1", "a6", "a7", "i1_dp1")
EWMA_SPAN = 32


class EWMAState(NamedTuple):
    hidden: torch.Tensor
    average: torch.Tensor

    def detach(self):
        """Detach both states for truncated backpropagation between chunks."""
        return EWMAState(self.hidden.detach(), self.average.detach())


class GRUEWMARegressor(nn.Module):
    def __init__(self, hidden_size=128, num_layers=1, dropout=0.0):
        super().__init__()
        self.register_buffer(
            "ewma_indices",
            torch.tensor([FEATURE_COLUMNS.index(name) for name in EWMA_FEATURES]),
        )
        self.gru = nn.GRU(
            N_FEATURES + len(EWMA_FEATURES),
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, len(TARGET_COLUMNS))

    def forward(self, features, hidden=None):
        """Return predictions and EWMAState; initialize EWMA from the first row.

        Each deviation is x_t - average_t, after updating the average with x_t.
        Thus the first deviation of a new sequence is zero. All rows update
        the state, independent of prediction or scoring masks.
        """
        if features.ndim != 3 or features.shape[-1] != N_FEATURES:
            raise ValueError(
                f"Expected features with shape [batch, steps, {N_FEATURES}]"
            )
        if features.shape[1] == 0:
            raise ValueError("Expected at least one input step")
        selected = features.index_select(-1, self.ewma_indices)
        if hidden is None:
            gru_hidden, average = None, selected[:, 0]
        else:
            gru_hidden, average = hidden
        deviations = []
        alpha = 2.0 / (EWMA_SPAN + 1)
        for row in selected.unbind(dim=1):
            average = average + alpha * (row - average)
            deviations.append(row - average)
        inputs = torch.cat((features, torch.stack(deviations, dim=1)), dim=-1)
        output, gru_hidden = self.gru(inputs, gru_hidden)
        predictions = self.head(self.dropout(output))
        return predictions, EWMAState(gru_hidden, average)
