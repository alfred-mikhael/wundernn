"""Registry and construction for causal feature-engineering pipelines."""

from __future__ import annotations

from utils import FEATURE_COLUMNS

from models.feature_engineering.composition import CombinedFeatures
from models.feature_engineering.lag_profile import LagProfileFeatures
from models.feature_engineering.ema import (
    AdaptiveEMAFeatures,
    EMAStdFeatures,
    EWMAFeatures,
    RandomEMAFeatures,
)
from models.feature_engineering.temporal import (
    LagFeatures,
    LocalStandardFeatures,
    MultiscaleFeatures,
    NormalizedSignedDifferences,
    StalenessFeatures,
    TemporalFeatures,
    UpdateAgeFeatures,
)
from models.feature_engineering.interface import compile_feature_engineering


FEATURE_CALLBACKS = {
    "signed_differences": NormalizedSignedDifferences,
    "staleness": StalenessFeatures,
    "local_standard": LocalStandardFeatures,
    "adaptive_ema": AdaptiveEMAFeatures,
    "combined": CombinedFeatures,
    "ema_std": EMAStdFeatures,
    "lag_profile": LagProfileFeatures,
    "lags": LagFeatures,
    "temporal": TemporalFeatures,
    "ewma": EWMAFeatures,
    "random_ema": RandomEMAFeatures,
    "update_age": UpdateAgeFeatures,
    "multiscale": MultiscaleFeatures,
}


def create_feature_engineering(
    name,
    parameters=None,
    *,
    feature_columns=FEATURE_COLUMNS,
    compile_streaming=False,
    compile_options=None,
):
    """Build one registered transform and optionally compile the whole pipeline."""
    try:
        factory = FEATURE_CALLBACKS[name]
    except KeyError as error:
        raise ValueError(f"Unknown feature engineering: {name}") from error
    feature = factory(
        **(parameters or {}),
        feature_columns=feature_columns,
    )
    if compile_streaming:
        feature = compile_feature_engineering(feature, **(compile_options or {}))
    return feature
