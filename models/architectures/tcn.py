"""Small streaming causal temporal convolutional network."""

from typing import NamedTuple

import torch
from torch import nn

from utils import N_FEATURES, TARGET_COLUMNS


class TCNState(NamedTuple):
    """Convolution context and optional engineered-feature state."""

    buffers: tuple[torch.Tensor, ...]
    features: object = None

    def detach(self):
        return TCNState(
            tuple(buffer.detach() for buffer in self.buffers),
            None if self.features is None else self.features.detach(),
        )


class CausalResidualBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilation, dropout):
        super().__init__()
        self.context = dilation * (kernel_size - 1)
        self.convolution = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            dilation=dilation,
        )
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.normalization = nn.LayerNorm(channels)

    def forward(self, inputs, buffer=None):
        if buffer is None:
            buffer = inputs.new_zeros(inputs.shape[0], inputs.shape[1], self.context)
        expected = (inputs.shape[0], inputs.shape[1], self.context)
        if buffer.shape != expected:
            raise ValueError(
                f"Expected TCN buffer shape {expected}, got {tuple(buffer.shape)}"
            )
        combined = torch.cat((buffer, inputs), dim=-1)
        residual = self.dropout(self.activation(self.convolution(combined)))
        output = self.normalization((inputs + residual).transpose(1, 2)).transpose(1, 2)
        return output, combined[..., -self.context :]


class CausalTCN(nn.Module):
    """Streaming temporal encoder with configurable input and output widths."""

    def __init__(self, input_size, output_size, channels=64, num_blocks=4,
                 kernel_size=3, dropout=0.1):
        super().__init__()
        if input_size <= 0 or output_size <= 0 or channels <= 0 or num_blocks <= 0 or kernel_size < 2:
            raise ValueError("TCN widths and block count must be positive; kernel size must be at least 2")
        self.input_projection = nn.Linear(input_size, channels)
        self.blocks = nn.ModuleList(
            CausalResidualBlock(channels, kernel_size, 2**index, dropout)
            for index in range(num_blocks)
        )
        self.layernorm = nn.LayerNorm(channels)
        self.dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(channels, output_size)

    @property
    def receptive_field(self):
        """Convolution window in rows; excludes history inside feature callbacks."""
        return 1 + sum(block.context for block in self.blocks)

    def forward(self, features, buffers=None):
        width = self.input_projection.in_features
        if features.ndim != 3 or features.shape[-1] != width or features.shape[1] == 0:
            raise ValueError(f"Expected nonempty features with shape [batch, steps, {width}]")
        buffers = (None,) * len(self.blocks) if buffers is None else buffers
        if len(buffers) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} TCN state buffers")
        output = self.input_projection(features).transpose(1, 2)
        next_buffers = []
        for block, buffer in zip(self.blocks, buffers):
            output, buffer = block(output, buffer)
            next_buffers.append(buffer)
        encoded = self.head(self.dropout(self.layernorm(output.transpose(1, 2))))
        return encoded, tuple(next_buffers)


class TCNRegressor(CausalTCN):
    """Causal TCN with state that preserves exact context between chunks.

    Defaults use 64 channels and four residual blocks with dilations 1, 2, 4,
    and 8. With kernel size 3, convolutions see the current row and the
    previous 30 rows. Optional compute_features callbacks can carry longer
    history and run on raw inputs before projection. Pass ``None`` at each
    sequence boundary to reset both convolution and feature state.
    """

    def __init__(
        self, channels=64, num_blocks=4, kernel_size=3, dropout=0.1,
        *, compute_features=None,
    ):
        input_size = (
            N_FEATURES if compute_features is None
            else getattr(compute_features, "output_size", None)
        )
        if compute_features is not None and (
            not callable(compute_features)
            or not isinstance(input_size, int)
            or isinstance(input_size, bool)
            or input_size < 1
        ):
            raise ValueError(
                "compute_features must be callable with a positive integer output_size"
            )
        super().__init__(
            input_size, len(TARGET_COLUMNS), channels, num_blocks, kernel_size, dropout,
        )
        self.compute_features = compute_features

    def forward(self, features, hidden=None):
        if features.ndim != 3 or features.shape[-1] != N_FEATURES:
            raise ValueError(
                f"Expected features with shape [batch, steps, {N_FEATURES}]"
            )
        if features.shape[1] == 0:
            raise ValueError("Expected at least one input step")
        buffers = None if hidden is None else hidden.buffers
        feature_state = None if hidden is None else hidden.features
        if self.compute_features is not None:
            expected = (*features.shape[:2], self.input_projection.in_features)
            features, feature_state = self.compute_features(features, feature_state)
            if features.shape != expected:
                raise ValueError(
                    f"Feature callback must return features with shape {expected}"
                )
        predictions, next_buffers = super().forward(features, buffers)
        return predictions, TCNState(next_buffers, feature_state)
