"""Opaque BF16 library call for the optional torch.compile backend."""
import torch


@torch.library.custom_op('wnn_bf16::bmm', mutates_args=())
def bf16_bmm(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    return torch.bmm(values, weights).float()


@bf16_bmm.register_fake
def fake_bf16_bmm(values, weights):
    return values.new_empty((values.shape[0], values.shape[1], weights.shape[2]), dtype=torch.float32)
