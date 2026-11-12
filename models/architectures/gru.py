"""Causal GRU with a two-target regression head."""

from torch import nn
from torch.nn.functional import gelu
import torch
from typing import NamedTuple


from utils import N_FEATURES, TARGET_COLUMNS
from models.feature_engineering import normalization_tensors


class GRUFeatureState(NamedTuple):
    # Recurrent state supports detach(): a tensor for GRU, a pair for LSTM.
    hidden: object
    features: object

    def detach(self):
        return GRUFeatureState(
            self.hidden.detach(),
            None if self.features is None else self.features.detach(),
        )


class RecurrentRegressor(nn.Module):
    """Standardize inputs using the tuple from calculate_normalization_constants.

    Constants are saved as buffers and restored with the model checkpoint.
    Omitting them initializes an identity transform, also suitable for loading
    a checkpoint. Zero-variance features use a scale of one.

    Optional compute_features follows models.feature_engineering's callback
    contract and receives standardized inputs. Its augmented inputs feed both
    the recurrent layer and the skip connection. GRUFeatureState carries both
    recurrent and feature state across chunks; pass None for a new sequence.
    """

    def __init__(
        self,
        hidden_size=128,
        num_layers=2,
        dropout=0.0,
        head_size=32,
        *,
        normalization_constants=None,
        compute_features=None,
    ):
        super().__init__()
        mean, scale = normalization_tensors(normalization_constants)
        self.register_buffer("feature_mean", mean)
        self.register_buffer("feature_scale", scale)
        self.compute_features = compute_features
        input_size = N_FEATURES
        if compute_features is not None:
            input_size = getattr(compute_features, "output_size", None)
            if (
                not callable(compute_features)
                or not isinstance(input_size, int)
                or input_size < 1
            ):
                raise ValueError(
                    "compute_features must be callable with a positive integer output_size"
                )
        # Keep architecture-specific names so existing GRU checkpoints still load.
        self.add_module(
            self._recurrent_name,
            self._recurrent_class(
                input_size,
                hidden_size,
                num_layers,
                batch_first=True,
            ),
        )
        self.dropout = nn.Dropout(dropout)
        self.layernorm = nn.LayerNorm(hidden_size)
        if not isinstance(head_size, int) or isinstance(head_size, bool) or head_size < 1:
            raise ValueError("head_size must be a positive integer")
        self.head1 = nn.Linear(hidden_size + input_size, head_size)
        self.head2 = nn.Linear(head_size, len(TARGET_COLUMNS))

    def condition_output(self, output, features):
        """Allow readout conditioning from normalized inputs before augmentation."""
        return output

    def forward(self, features, hidden=None):
        recurrent = getattr(self, self._recurrent_name)
        if (
            features.ndim != 3
            or features.shape[-1] != N_FEATURES
            or features.shape[1] == 0
        ):
            raise ValueError(
                f"Expected nonempty features with shape [batch, steps, {N_FEATURES}]"
            )
        features = (features - self.feature_mean) / self.feature_scale
        normalized_features = features
        feature_state = None
        if self.compute_features is not None:
            hidden, feature_state = (None, None) if hidden is None else hidden
            expected = (*features.shape[:2], recurrent.input_size)
            features, feature_state = self.compute_features(features, feature_state)
            if features.shape != expected:
                raise ValueError(
                    f"Feature callback must return features with shape {expected}"
                )
        output, hidden = recurrent(features, hidden)
        output = self.layernorm(output)
        output = self.condition_output(output, normalized_features)
        combined = torch.cat((self.dropout(output), features), dim=-1)
        if self.compute_features is not None:
            hidden = GRUFeatureState(hidden, feature_state)
        return self.head2(gelu(self.head1(combined))), hidden


class GRURegressor(RecurrentRegressor):
    """Causal GRU with shared input normalization, feature callbacks, and head."""

    _recurrent_name = "gru"
    _recurrent_class = nn.GRU
