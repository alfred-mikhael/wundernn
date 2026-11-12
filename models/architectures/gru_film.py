"""GRU readout conditioned on the current row's auxiliary inputs."""

from torch import nn

from models.architectures.gru import GRURegressor
from utils import FEATURE_COLUMNS


class FiLMGRURegressor(GRURegressor):
    """Modulate the existing normalized GRU output using a0 through a7.

    Apply ``(1 + scale) * output + shift`` after LayerNorm and before
    dropout and the prediction head. Conditioning uses the current row's
    auxiliary inputs after input normalization, before feature engineering.
    The recurrence, input skip connection, and streaming state are unchanged.

    Zero initialization makes the modulation an identity. A matching GRU
    state dict can be loaded with ``strict=False``; the only missing keys
    should be ``conditioning.weight`` and ``conditioning.bias``. Checkpoints
    saved from this architecture should be loaded with the default strict
    validation instead.
    """

    def __init__(
        self, hidden_size=128, num_layers=2, dropout=0.0, head_size=32, *,
        normalization_constants=None, compute_features=None,
    ):
        super().__init__(
            hidden_size, num_layers, dropout, head_size,
            normalization_constants=normalization_constants,
            compute_features=compute_features,
        )
        self.auxiliary_indices = tuple(FEATURE_COLUMNS.index(f"a{i}") for i in range(8))
        self.conditioning = nn.Linear(len(self.auxiliary_indices), 2 * hidden_size)
        nn.init.zeros_(self.conditioning.weight)
        nn.init.zeros_(self.conditioning.bias)

    def condition_output(self, output, features):
        """Condition the readout without modifying the recurrent hidden state."""
        context = features[..., self.auxiliary_indices]
        scale, shift = self.conditioning(context).chunk(2, dim=-1)
        return (1 + scale) * output + shift
