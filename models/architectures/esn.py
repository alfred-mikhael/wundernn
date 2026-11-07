"""Fixed echo-state reservoir with a trainable linear readout."""

import math

import torch
from torch import nn

from models.architectures.linear_regression import LinearRegressor
from utils import N_FEATURES


class EchoStateFeatures(nn.Module):
    """Dense tanh reservoir; pass None to reset at a sequence boundary."""

    def __init__(self, hidden_size=256, spectral_radius=0.9, leak_rate=0.3, input_scale=1.0, seed=42):
        super().__init__()
        if not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")
        if not all(math.isfinite(value) and value > 0 for value in (spectral_radius, leak_rate, input_scale)):
            raise ValueError("Reservoir parameters must be finite and positive")
        if leak_rate > 1:
            raise ValueError("leak_rate must be at most one")
        self.output_size = hidden_size
        generator = torch.Generator().manual_seed(seed)
        inputs = torch.randn(N_FEATURES, hidden_size, generator=generator) * (input_scale / math.sqrt(N_FEATURES))
        recurrent = torch.randn(hidden_size, hidden_size, generator=generator)
        radius = torch.linalg.eigvals(recurrent.double()).abs().max()
        recurrent *= spectral_radius / radius
        self.register_buffer("input_weights", inputs)
        self.register_buffer("recurrent_weights", recurrent)
        self.register_buffer("leak_rate", torch.tensor(leak_rate))

    @torch.no_grad()
    def forward(self, features, state=None):
        expected = (features.shape[0], self.output_size)
        state = features.new_zeros(expected) if state is None else state
        if state.shape != expected:
            raise ValueError(f"Expected reservoir state with shape {expected}")
        outputs = []
        for projected in (features @ self.input_weights).unbind(dim=1):
            candidate = torch.tanh(projected + state @ self.recurrent_weights)
            state = state + self.leak_rate * (candidate - state)
            outputs.append(state)
        return torch.stack(outputs, dim=1), state


class ESNRegressor(LinearRegressor):
    """Only the linear readout is optimized; reservoir weights are saved buffers."""

    def __init__(self, hidden_size=256, spectral_radius=0.9, leak_rate=0.3, input_scale=1.0,
                 seed=42, *, normalization_constants=None):
        super().__init__(
            normalization_constants=normalization_constants,
            compute_features=EchoStateFeatures(hidden_size, spectral_radius, leak_rate, input_scale, seed),
        )
