"""Shared validation and normalization helpers for feature transforms."""

import torch

from utils import N_FEATURES

def normalization_tensors(constants=None):
    """Validate training statistics and use identity scales for constant inputs."""
    mean, std = (
        (torch.zeros(N_FEATURES), torch.ones(N_FEATURES))
        if constants is None
        else constants
    )
    mean = torch.as_tensor(mean, dtype=torch.float32).detach().clone()
    std = torch.as_tensor(std, dtype=torch.float32).detach().clone()
    if mean.shape != (N_FEATURES,) or std.shape != (N_FEATURES,):
        raise ValueError(f"Normalization constants must have shape ({N_FEATURES},)")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
        raise ValueError("Normalization constants must be finite")
    if (std < 0).any():
        raise ValueError("Standard deviations must be nonnegative")
    return mean, torch.where(std > 0, std, 1.0)
