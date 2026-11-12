"""Causal feature transforms, calibration, and the shared construction API."""

from models.feature_engineering.adaptive import (
    EMABank,
    EMAState,
    calibrate_adaptive_ema,
    ema_scan,
    fit_scaler,
)
from models.feature_engineering.feature_engineering import (
    FEATURE_CALLBACKS,
    create_feature_engineering,
)
from models.feature_engineering.common import normalization_tensors
from models.feature_engineering.composition import CombinedFeatureState, CombinedFeatures
from models.feature_engineering.ema import (
    AdaptiveEMAFeatures,
    EMAStdFeatures,
    EWMAFeatures,
    RandomEMAFeatures,
    exponential_moving_average,
)
from models.feature_engineering.statistics import (
    EMAStatisticsState,
    ExpectedMovingVarianceFeatures,
    exponential_moving_statistics,
    exponential_moving_variance,
    positive_offsets,
    single_row_ema_std_features,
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
from models.feature_engineering.interface import (
    CompiledFeatureEngineering,
    FeatureEngineering,
    compile_feature_engineering,
)

__all__ = [
    "AdaptiveEMAFeatures",
    "CombinedFeatureState",
    "CombinedFeatures",
    "CompiledFeatureEngineering",
    "EMABank",
    "EMAState",
    "EMAStatisticsState",
    "EMAStdFeatures",
    "EWMAFeatures",
    "ExpectedMovingVarianceFeatures",
    "FEATURE_CALLBACKS",
    "FeatureEngineering",
    "LagFeatures",
    "LocalStandardFeatures",
    "MultiscaleFeatures",
    "NormalizedSignedDifferences",
    "RandomEMAFeatures",
    "StalenessFeatures",
    "TemporalFeatures",
    "UpdateAgeFeatures",
    "calibrate_adaptive_ema",
    "compile_feature_engineering",
    "create_feature_engineering",
    "ema_scan",
    "exponential_moving_average",
    "exponential_moving_statistics",
    "exponential_moving_variance",
    "fit_scaler",
    "normalization_tensors",
    "positive_offsets",
    "single_row_ema_std_features",
]
