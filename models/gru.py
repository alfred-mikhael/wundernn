"""Causal GRU with a two-target regression head."""
from torch import nn

from utils import N_FEATURES, TARGET_COLUMNS


class GRURegressor(nn.Module):
    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(N_FEATURES, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_size, len(TARGET_COLUMNS))

    def forward(self, features, hidden=None):
        output, hidden = self.gru(features, hidden)
        return self.head(self.dropout(output)), hidden
