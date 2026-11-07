"""Small causal Transformer with a bounded, per-layer key/value cache."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from utils import N_FEATURES, TARGET_COLUMNS


class TransformerState(NamedTuple):
    """Keys/values: [layers, batch, heads, window - 1, head_size].

    valid: [window - 1], marking populated cache slots during warm-up.
    All sequences in a batch advance together, as in the training harness.
    """

    keys: torch.Tensor
    values: torch.Tensor
    valid: torch.Tensor

    def detach(self):
        return TransformerState(*(tensor.detach() for tensor in self))


class CausalTransformerBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, window_size, dropout):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = hidden_size // num_heads
        self.context = window_size - 1
        self.attention_norm = nn.LayerNorm(hidden_size)
        self.qkv = nn.Linear(hidden_size, 3 * hidden_size)
        self.attention_output = nn.Linear(hidden_size, hidden_size)
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, window_size))
        self.feedforward_norm = nn.LayerNorm(hidden_size)
        self.feedforward = nn.Sequential(
            nn.Linear(hidden_size, 2 * hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_size, hidden_size),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, inputs, cached_keys, cached_values, ages, allowed):
        batch, steps, width = inputs.shape
        projected = self.qkv(self.attention_norm(inputs))
        query, key, value = projected.reshape(
            batch, steps, 3, self.num_heads, self.head_size
        ).permute(2, 0, 3, 1, 4).unbind(0)
        key = torch.cat((cached_keys, key), dim=2)
        value = torch.cat((cached_values, value), dim=2)
        bias = self.relative_bias[:, ages].masked_fill(~allowed, float("-inf"))
        attended = F.scaled_dot_product_attention(
            query, key, value, attn_mask=bias.unsqueeze(0), dropout_p=0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch, steps, width)
        output = inputs + self.dropout(self.attention_output(attended))
        output = output + self.dropout(self.feedforward(self.feedforward_norm(output)))
        start = key.shape[2] - self.context
        return output, key[:, :, start:], value[:, :, start:]


class TransformerRegressor(nn.Module):
    """Predict two targets using local causal self-attention.

    Defaults: width 112 (raw inputs, no projection), two blocks, two heads,
    feed-forward width 224, and a 32-row window including the current row.
    Learned per-head relative biases encode age without absolute positions.
    Stacked blocks extend the raw-input receptive field: two blocks see up to
    63 rows, although each attention operation sees at most 32 positions.

    forward(features, hidden=None) returns [batch, steps, targets] and a
    TransformerState. Pass None at sequence boundaries; detach between training
    chunks. In evaluation, chunks and single-row calls produce the same result.
    The fixed-size cache excludes the current row and masks unfilled slots.
    Training uses a dense band mask within each chunk, so keep chunks bounded.
    """

    def __init__(
        self, hidden_size=N_FEATURES, num_layers=2, dropout=0.1, *,
        num_heads=2, window_size=32,
    ):
        super().__init__()
        sizes = (hidden_size, num_layers, num_heads, window_size)
        if any(not isinstance(size, int) or isinstance(size, bool) or size < 1 for size in sizes):
            raise ValueError("Model dimensions must be positive integers")
        if hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.window_size = window_size
        self.input_projection = (
            nn.Identity() if hidden_size == N_FEATURES else nn.Linear(N_FEATURES, hidden_size)
        )
        self.blocks = nn.ModuleList(
            CausalTransformerBlock(hidden_size, num_heads, window_size, dropout)
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(hidden_size)
        self.head = nn.Linear(hidden_size, len(TARGET_COLUMNS))

    @property
    def receptive_field(self):
        return 1 + self.num_layers * (self.window_size - 1)

    def initial_state(self, features):
        """Create empty caches matching a feature tensor's batch, dtype and device."""
        shape = (
            self.num_layers, features.shape[0], self.num_heads,
            self.window_size - 1, self.hidden_size // self.num_heads,
        )
        return TransformerState(
            features.new_zeros(shape), features.new_zeros(shape),
            torch.zeros(self.window_size - 1, dtype=torch.bool, device=features.device),
        )

    def forward(self, features, hidden=None):
        if features.ndim != 3 or features.shape[-1] != N_FEATURES or features.shape[1] == 0:
            raise ValueError(f"Expected nonempty features with shape [batch, steps, {N_FEATURES}]")
        hidden = self.initial_state(features) if hidden is None else hidden
        expected = (
            self.num_layers, features.shape[0], self.num_heads,
            self.window_size - 1, self.hidden_size // self.num_heads,
        )
        if hidden.keys.shape != expected or hidden.values.shape != expected:
            raise ValueError(f"Expected key/value state with shape {expected}")
        if hidden.valid.shape != (self.window_size - 1,) or hidden.valid.dtype != torch.bool:
            raise ValueError("Expected a boolean validity mask with window_size - 1 entries")
        steps, context = features.shape[1], self.window_size - 1
        valid = torch.cat((hidden.valid, torch.ones(steps, dtype=torch.bool, device=features.device)))
        queries = torch.arange(steps, device=features.device) + context
        positions = torch.arange(context + steps, device=features.device)
        ages = queries[:, None] - positions[None, :]
        allowed = (ages >= 0) & (ages < self.window_size) & valid[None, :]
        ages = ages.clamp(0, context)
        output, keys, values = self.input_projection(features), [], []
        for index, block in enumerate(self.blocks):
            output, key, value = block(
                output, hidden.keys[index], hidden.values[index], ages, allowed,
            )
            keys.append(key)
            values.append(value)
        state = TransformerState(torch.stack(keys), torch.stack(values), valid[steps:])
        return self.head(self.output_norm(output)), state
