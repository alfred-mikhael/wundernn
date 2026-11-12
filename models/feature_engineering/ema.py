"""Fixed, adaptive, projected, and standardized EMA feature transforms."""

import math

import torch
from torch import nn

from models.feature_engineering.adaptive import EMABank
from models.feature_engineering.common import normalization_tensors
from models.feature_engineering.statistics import (
    exponential_moving_statistics,
    positive_offsets,
    single_row_ema_std_features,
)
from utils import FEATURE_COLUMNS, N_FEATURES

def exponential_moving_average(features, alpha, state=None):
    """Return causal EMA values and final state, initializing from the first row."""
    average = features[:, 0] if state is None else state
    values = []
    for row in features.unbind(dim=1):
        average = average + alpha * (row - average)
        values.append(average)
    return torch.stack(values, dim=1), average


class EWMAFeatures:
    """Append x_t - EWMA_t for each span, ordered by span then input.

    Include the current row in every update. The legacy span argument and
    single-span state shape remain supported for existing callers.
    """

    output_size = 2 * N_FEATURES

    def __init__(self, span=None, *, spans=None, feature_columns=FEATURE_COLUMNS):
        if span is not None and spans is not None:
            raise ValueError("Specify span or spans, not both")
        self.spans = positive_offsets(
            (64 if span is None else span,) if spans is None else spans,
            "spans",
        )
        if not self.spans:
            raise ValueError("spans must not be empty")
        self.span = self.spans[0] if len(self.spans) == 1 else None
        self.output_size = len(feature_columns) * (1 + len(self.spans))

    def __call__(self, features, state=None):
        if len(self.spans) == 1:
            averages, state = exponential_moving_average(
                features, 2.0 / (self.span + 1), state
            )
            return torch.cat((features, features - averages), dim=-1), state
        expanded = features.unsqueeze(2).expand(-1, -1, len(self.spans), -1)
        alpha = features.new_tensor([2.0 / (span + 1) for span in self.spans]).view(
            1, -1, 1
        )
        averages, state = exponential_moving_average(expanded, alpha, state)
        deviations = (expanded - averages).flatten(start_dim=2)
        return torch.cat((features, deviations), dim=-1), state


class AdaptiveEMAFeatures(nn.Module):
    """Append deviations from a volatility-adaptive EMA in input units.

    Volatility is the EW RMS of training-standardized input differences,
    pooled across channels per sequence. The previous row's volatility sets
    the half-life multiplier to clip(reference / volatility, 0.25, 4).
    Calibration must be fitted on training data and is persisted in metadata.
    """

    def __init__(self, *, calibration, spans=(64,), feature_columns=FEATURE_COLUMNS):
        super().__init__()
        self.spans = positive_offsets(spans, "spans")
        if not self.spans:
            raise ValueError("spans must not be empty")
        if min(self.spans) < 2:
            raise ValueError("Adaptive EMA spans must be at least 2")
        mean, scale = normalization_tensors(
            (calibration["raw_mean"], calibration["raw_scale"])
        )
        reference = calibration["reference_volatility"]
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError("reference_volatility must be finite and positive")
        positive_offsets([calibration["volatility_span"]], "volatility_span")
        if calibration["volatility_scaling"] != "inverse" or list(
            calibration["horizon_ratio_bounds"]
        ) != [0.25, 4.0]:
            raise ValueError(
                "Adaptive EMA requires inverse scaling with bounds [0.25, 4]"
            )
        self.calibration = dict(
            calibration, raw_mean=mean.tolist(), raw_scale=scale.tolist()
        )
        indices = [FEATURE_COLUMNS.index(column) for column in feature_columns]
        branch_calibration = dict(
            self.calibration,
            raw_mean=mean[indices].tolist(),
            raw_scale=scale[indices].tolist(),
        )
        self.bank = EMABank(
            [dict(span=span, adaptive=True) for span in self.spans], branch_calibration
        )
        self.input_size = len(feature_columns)
        self.output_size = self.input_size * (1 + len(self.spans))

    def forward(self, features, state=None):
        if (
            features.ndim != 3
            or features.shape[-1] != self.input_size
            or features.shape[1] == 0
        ):
            raise ValueError(
                f"Expected nonempty features with shape [batch, steps, {self.input_size}]"
            )
        blocks, state = self.bank(features, state)
        deviations = (blocks[:, :, 1:] * self.bank.raw_scale).flatten(start_dim=2)
        return torch.cat((features, deviations), dim=-1), state


class RandomEMAFeatures(nn.Module):
    """Fixed Gaussian projections, each smoothed at its own random half-life.

    By default, project 112 inputs into 1,024 channels with independent
    N(0, 1/112) weights and sample half-lives log-uniformly from 1 to 4,096
    rows. Return only the EMA values, without appending raw inputs or taking
    deviations. This callback does not normalize inputs. Projection weights,
    half-lives, and update rates are frozen buffers included in checkpoints.

    Initialize every average from the first projected row; include the current
    row in every update. Pass None at sequence boundaries and carry the returned
    tensor across chunks, including warm-up. Sampling uses a local generator.
    """

    def __init__(
        self,
        num_features=1024,
        min_half_life=1.0,
        max_half_life=4096.0,
        seed=42,
        *,
        feature_columns=FEATURE_COLUMNS,
    ):
        super().__init__()
        if (
            not isinstance(num_features, int)
            or isinstance(num_features, bool)
            or num_features < 1
        ):
            raise ValueError("num_features must be a positive integer")
        if (
            not math.isfinite(min_half_life)
            or not math.isfinite(max_half_life)
            or not 0 < min_half_life <= max_half_life
        ):
            raise ValueError(
                "EMA half-lives must be finite with 0 < minimum <= maximum"
            )
        self.output_size = num_features
        self.num_features = num_features
        self.min_half_life = float(min_half_life)
        self.max_half_life = float(max_half_life)
        self.seed = seed
        self.input_size = len(feature_columns)
        generator = torch.Generator().manual_seed(seed)
        logarithms = torch.empty(num_features).uniform_(
            math.log(min_half_life),
            math.log(max_half_life),
            generator=generator,
        )
        half_lives = logarithms.exp().clamp(min_half_life, max_half_life)
        projection = torch.randn(
            self.input_size, num_features, generator=generator
        ) / math.sqrt(self.input_size)
        self.register_buffer("projection", projection)
        self.register_buffer("half_lives", half_lives)
        self.register_buffer("alpha", -torch.expm1(-math.log(2.0) / half_lives))

    def forward(self, features, state=None):
        if (
            features.ndim != 3
            or features.shape[-1] != self.input_size
            or features.shape[1] == 0
        ):
            raise ValueError(
                f"Expected nonempty features with shape [batch, steps, {self.input_size}]"
            )
        expected = (features.shape[0], self.output_size)
        if state is not None and state.shape != expected:
            raise ValueError(f"Expected EMA state with shape {expected}")
        return exponential_moving_average(features @ self.projection, self.alpha, state)



class EMAStdFeatures(nn.Module):
    """Append EW standard deviations with a direct single-row streaming path.

    Coefficients are cached buffers, rebuilt from spans when the input device
    or dtype changes. They are nonpersistent to preserve existing checkpoint
    keys. Chunked calls retain variance history only, using the same update.

    compile_streaming() opts into compiling the single-row path for this
    instance, specializing to fixed streaming shapes by default. It is a
    runtime setting, not saved in checkpoints; use an
    uncompiled instance for export. Warm up fresh and carried states before
    measuring latency. Default execution requires no compilation.
    """

    def __init__(self, spans=(64,), *, feature_columns=FEATURE_COLUMNS):
        super().__init__()
        self.spans = positive_offsets(spans, "spans")
        if not self.spans:
            raise ValueError("spans must not be empty")
        self.input_size = len(feature_columns)
        self.output_size = self.input_size * (1 + len(self.spans))
        self._rates = tuple(2.0 / (span + 1) for span in self.spans)
        alpha = torch.tensor(self._rates, dtype=torch.float32).view(1, -1, 1)
        self.register_buffer("alpha", alpha, persistent=False)
        self.register_buffer("decay", 1 - alpha, persistent=False)
        self._coefficient_key = (alpha.device, alpha.dtype)
        self._streaming_step = single_row_ema_std_features

    def compile_streaming(self, **options):
        """Compile once on request; options are forwarded to torch.compile."""
        options.setdefault("fullgraph", True)
        options.setdefault("dynamic", False)
        self._streaming_step = torch.compile(
            single_row_ema_std_features, **options,
        )
        return self

    def forward(self, features, state=None):
        if features.ndim != 3 or features.shape[1] == 0:
            raise ValueError(
                "Expected nonempty features with shape [batch, steps, channels]"
            )
        key = (features.device, features.dtype)
        if key != self._coefficient_key:
            self.alpha = features.new_tensor(self._rates).view(1, -1, 1)
            self.decay = 1 - self.alpha
            self._coefficient_key = key
        if features.shape[1] == 1:
            return self._streaming_step(features, self.alpha, self.decay, state)
        _, stds, state = exponential_moving_statistics(
            features, self.spans, state, return_means=False,
            alpha=self.alpha, decay=self.decay,
        )
        return torch.cat((features, stds), dim=-1), state
