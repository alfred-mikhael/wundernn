"""Linear readouts for raw, standardized, or causal engineered features."""

from torch import nn

from models.feature_engineering import normalization_tensors
from utils import N_FEATURES, TARGET_COLUMNS


class LinearRegressor(nn.Module):
    """Train an affine map; optional feature state is carried between chunks."""

    def __init__(self, *, normalization_constants=None, compute_features=None):
        super().__init__()
        mean, scale = normalization_tensors(normalization_constants)
        self.register_buffer("feature_mean", mean)
        self.register_buffer("feature_scale", scale)
        self.compute_features = compute_features
        width = N_FEATURES if compute_features is None else compute_features.output_size
        self.readout = nn.Linear(width, len(TARGET_COLUMNS))

    def forward(self, features, hidden=None):
        if features.ndim != 3 or features.shape[-1] != N_FEATURES or features.shape[1] == 0:
            raise ValueError(f"Expected nonempty features with shape [batch, steps, {N_FEATURES}]")
        features = (features - self.feature_mean) / self.feature_scale
        if self.compute_features is not None:
            features, hidden = self.compute_features(features, hidden)
        return self.readout(features), hidden
