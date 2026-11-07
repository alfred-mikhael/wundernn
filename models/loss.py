"""Mean-reduced training objectives for the two regression targets."""
from torch.nn import functional as F

from utils import METRIC_CLIP


def raw_mse(predictions, targets):
    """MSE against the original targets."""
    return F.mse_loss(predictions, targets)


def clipped_mse(predictions, targets):
    """MSE against targets clipped to the scoring range; predictions stay raw."""
    return F.mse_loss(predictions, targets.clamp(-METRIC_CLIP, METRIC_CLIP))


def weighted_clipped_mse(predictions, targets):
    """Weight by absolute clipped targets, normalize per target, then average.

    Predictions remain unclipped. A target with zero total weight contributes zero.
    """
    clipped_targets = targets.clamp(-METRIC_CLIP, METRIC_CLIP)
    weights = clipped_targets.abs()
    errors = (predictions - clipped_targets).square()
    numerator = (weights * errors).reshape(-1, targets.shape[-1]).sum(dim=0)
    denominator = weights.reshape(-1, targets.shape[-1]).sum(dim=0)
    return (numerator / denominator.clamp_min(1e-8)).mean()


def smooth_l1(predictions, targets):
    """Smooth L1 against the original targets, with transition beta=1."""
    return F.smooth_l1_loss(predictions, targets, beta=1.0)


LOSS_FUNCTIONS = {
    "raw_mse": raw_mse,
    "clipped_mse": clipped_mse,
    "weighted_clipped_mse": weighted_clipped_mse,
    "smooth_l1": smooth_l1,
}
