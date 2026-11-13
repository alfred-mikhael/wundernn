"""Mean-reduced training objectives for the two regression targets."""
import math

from torch.nn import functional as F

from utils import METRIC_CLIP


def raw_mse(predictions, targets):
    """MSE against the original targets."""
    return F.mse_loss(predictions, targets)


def clipped_mse(predictions, targets):
    """MSE against targets clipped to the scoring range; predictions stay raw."""
    return F.mse_loss(predictions, targets.clamp(-METRIC_CLIP, METRIC_CLIP))


def weighted_clipped_mse(predictions, targets, alpha=1.0):
    """Weight by abs(clipped target)**alpha, normalize per target, then average.

    Predictions remain unclipped. A target with zero total weight contributes zero.
    At alpha=0 all rows have unit weight, including zero targets.
    """
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("Loss alpha must be finite and nonnegative")
    clipped_targets = targets.clamp(-METRIC_CLIP, METRIC_CLIP)
    weights = clipped_targets.abs().pow(alpha)
    errors = (predictions - clipped_targets).square()
    numerator = (weights * errors).reshape(-1, targets.shape[-1]).sum(dim=0)
    denominator = weights.reshape(-1, targets.shape[-1]).sum(dim=0)
    return (numerator / denominator.clamp_min(1e-8)).mean()


def cosine_loss_alpha(initial, final, epoch, *, start_epoch, epochs):
    """Use initial on the first epoch and final on the last; clamp thereafter.

    A one-epoch phase uses initial because there is no transition interval.
    """
    if final is None or epochs == 1:
        return initial
    progress = min(1.0, max(0.0, (epoch - start_epoch) / (epochs - 1)))
    return final + (initial - final) * (1 + math.cos(math.pi * progress)) / 2


def smooth_l1(predictions, targets):
    """Smooth L1 against the original targets, with transition beta=1."""
    return F.smooth_l1_loss(predictions, targets, beta=1.0)


LOSS_FUNCTIONS = {
    "raw_mse": raw_mse,
    "clipped_mse": clipped_mse,
    "weighted_clipped_mse": weighted_clipped_mse,
    "smooth_l1": smooth_l1,
}
