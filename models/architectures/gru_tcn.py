"""GRU with jointly learned causal TCN features."""

import torch
from torch import nn

from models.architectures.gru import GRURegressor
from models.architectures.tcn import CausalTCN, TCNState
from utils import N_FEATURES


class TCNFeatures(nn.Module):
    """Append learned temporal features to the same inputs consumed by the TCN."""

    def __init__(self, k=32, *, channels=64, num_blocks=4, kernel_size=3,
                 dropout=0.1, compute_features=None):
        super().__init__()
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be a positive integer")
        input_size = N_FEATURES if compute_features is None else getattr(compute_features, "output_size", None)
        if compute_features is not None and (
            not callable(compute_features) or not isinstance(input_size, int)
            or isinstance(input_size, bool) or input_size < 1
        ):
            raise ValueError("compute_features must be callable with a positive integer output_size")
        self.compute_features = compute_features
        self.encoder = CausalTCN(input_size, k, channels, num_blocks, kernel_size, dropout)
        self.output_size = input_size + k

    def forward(self, features, state=None):
        feature_state = None if state is None else state.features
        if self.compute_features is not None:
            expected = (*features.shape[:2], self.encoder.input_projection.in_features)
            features, feature_state = self.compute_features(features, feature_state)
            if features.shape != expected:
                raise ValueError(f"Feature callback must return features with shape {expected}")
        learned, buffers = self.encoder(features, None if state is None else state.buffers)
        return torch.cat((features, learned), dim=-1), TCNState(buffers, feature_state)


class GRUWithTCNFeatures(GRURegressor):
    """Feed raw/engineered inputs plus k learned temporal features to a GRU.

    Feature engineering runs once per chunk, after optional input normalization.
    Both networks receive those inputs. The existing GRU head also receives the
    concatenated inputs. GRU, TCN, and feature states carry across chunks, detach
    together for truncated backpropagation, and reset when hidden=None.
    """

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.1, head_size=32, *, k=32,
                 tcn_channels=64, tcn_blocks=4, tcn_kernel_size=3,
                 normalization_constants=None, compute_features=None):
        temporal_features = TCNFeatures(
            k, channels=tcn_channels, num_blocks=tcn_blocks,
            kernel_size=tcn_kernel_size, dropout=dropout, compute_features=compute_features,
        )
        super().__init__(
            hidden_size, num_layers, dropout, head_size,
            normalization_constants=normalization_constants,
            compute_features=temporal_features,
        )
