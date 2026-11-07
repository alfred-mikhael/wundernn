"""Per-row multilayer perceptron with optional causal feature engineering."""

from torch import nn

from models.architectures.linear_regression import LinearRegressor
from utils import TARGET_COLUMNS


class MLPRegressor(LinearRegressor):
    """Reuse input normalization and feature state; replace the linear readout.

    Each row is processed independently after the feature callback. Temporal
    context comes only from that callback, whose state resets with hidden=None.
    num_layers counts hidden layers, excluding the final two-target projection.
    """

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.1, *,
                 normalization_constants=None, compute_features=None):
        if not isinstance(hidden_size, int) or isinstance(hidden_size, bool) or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")
        if not isinstance(num_layers, int) or isinstance(num_layers, bool) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        super().__init__(
            normalization_constants=normalization_constants,
            compute_features=compute_features,
        )
        width = self.readout.in_features
        layers = []
        for _ in range(num_layers):
            layers.extend((nn.Linear(width, hidden_size), nn.GELU(), nn.Dropout(dropout)))
            width = hidden_size
        layers.append(nn.Linear(width, len(TARGET_COLUMNS)))
        self.readout = nn.Sequential(*layers)
