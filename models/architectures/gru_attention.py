"""GRU with bounded causal attention over its recent recurrent outputs."""

from typing import NamedTuple

import torch
from torch import nn

from models.architectures.gru import GRURegressor


class AttentionGRUState(NamedTuple):
    recurrent: torch.Tensor
    memory: torch.Tensor

    def detach(self):
        return AttentionGRUState(self.recurrent.detach(), self.memory.detach())


class AttentiveGRULayer(nn.Module):
    """Keep GRU recurrence unchanged and add attention only to its readout.

    Memory stores at most window_size - 1 normalized GRU outputs. Attention
    includes the current row and never sees future rows. Learned per-head
    relative biases encode row age. Cache and recurrence reset together.
    """

    def __init__(self, recurrent, num_heads=2, window_size=32):
        super().__init__()
        for value in (num_heads, window_size):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError("Attention heads and window must be positive integers")
        if recurrent.hidden_size % num_heads:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.recurrent = recurrent
        self.input_size = recurrent.input_size
        self.window_size = window_size
        self.num_heads = num_heads
        self.norm = nn.LayerNorm(recurrent.hidden_size)
        self.attention = nn.MultiheadAttention(recurrent.hidden_size, num_heads, batch_first=True)
        self.relative_bias = nn.Parameter(torch.zeros(num_heads, window_size))

    def forward(self, inputs, hidden=None):
        output, recurrent = self.recurrent(inputs, None if hidden is None else hidden.recurrent)
        current = self.norm(output)
        memory = current[:, :0] if hidden is None else hidden.memory
        keys = torch.cat((memory, current), dim=1)
        queries = torch.arange(current.shape[1], device=inputs.device) + memory.shape[1]
        positions = torch.arange(keys.shape[1], device=inputs.device)
        ages = queries[:, None] - positions[None, :]
        allowed = (ages >= 0) & (ages < self.window_size)
        bias = self.relative_bias[:, ages.clamp(0, self.window_size - 1)]
        bias = bias.masked_fill(~allowed, float("-inf"))
        bias = bias.unsqueeze(0).expand(inputs.shape[0], -1, -1, -1).reshape(
            inputs.shape[0] * self.num_heads, current.shape[1], keys.shape[1],
        )
        attended, _ = self.attention(current, keys, keys, attn_mask=bias, need_weights=False)
        context = self.window_size - 1
        memory = keys[:, -context:].clone() if context else keys[:, :0].clone()
        return output + attended, AttentionGRUState(recurrent, memory)


class AttentionGRURegressor(GRURegressor):
    """Reuse GRU normalization, feature callbacks, dropout, and skip-connected head."""

    def __init__(self, hidden_size=128, num_layers=2, dropout=0.0, *, num_heads=2,
                 window_size=32, head_size=32, normalization_constants=None,
                 compute_features=None):
        super().__init__(hidden_size, num_layers, dropout, head_size,
                         normalization_constants=normalization_constants, compute_features=compute_features)
        self.gru = AttentiveGRULayer(self.gru, num_heads, window_size)
