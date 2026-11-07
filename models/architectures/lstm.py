"""Causal LSTM using the same preprocessing and prediction head as the GRU."""

from typing import NamedTuple

import torch
from torch import nn

from models.architectures.gru import RecurrentRegressor


class LSTMState(NamedTuple):
    hidden: torch.Tensor
    cell: torch.Tensor

    def detach(self):
        return LSTMState(self.hidden.detach(), self.cell.detach())


class _LSTM(nn.LSTM):
    """Keep PyTorch's LSTM implementation, adding the trainer's detach API."""

    def forward(self, features, state=None):
        output, (hidden, cell) = super().forward(features, state)
        return output, LSTMState(hidden, cell)


class LSTMRegressor(RecurrentRegressor):
    """Accept the same constructor arguments and feature callbacks as GRURegressor.

    Normalization precedes feature engineering; augmented features feed both
    the LSTM and the skip connection. Without a callback, forward returns an
    LSTMState. With a callback, GRUFeatureState wraps that pair and the feature
    state. Both support detach() for truncated backpropagation. Pass None to
    reset all state at a sequence boundary. Dropout applies to recurrent outputs,
    matching the GRU; the recurrent layer is a plain, unidirectional nn.LSTM.
    """

    _recurrent_name = "lstm"
    _recurrent_class = _LSTM
