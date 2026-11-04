"""Causal feature engineering shared by LightGBM training and inference."""

from typing import NamedTuple

import numpy as np

from utils import FEATURE_COLUMNS


EWMA_FEATURES = ("i0_p1", "i0_dp0", "i1_p1", "a6", "a7", "i1_dp1")
EWMA_SPANS = (8, 64)
EWMA_INDICES = tuple(FEATURE_COLUMNS.index(name) for name in EWMA_FEATURES)
EWMA_DEVIATION_COLUMNS = [
    f"{name}_ewma_deviation_span_{span}"
    for span in EWMA_SPANS
    for name in EWMA_FEATURES
]
MODEL_FEATURE_COLUMNS = [*FEATURE_COLUMNS, *EWMA_DEVIATION_COLUMNS]


class EWMAFeatureState(NamedTuple):
    averages: tuple[np.ndarray, ...]


def engineer_step(features, state=None):
    """Engineer one row and return the state required by the next row."""
    features = np.asarray(features, dtype=np.float32)
    if features.shape != (len(FEATURE_COLUMNS),) or not np.isfinite(features).all():
        raise ValueError(f"Expected {len(FEATURE_COLUMNS)} finite raw features")
    selected = features[list(EWMA_INDICES)]
    previous = (None,) * len(EWMA_SPANS) if state is None else state.averages
    if len(previous) != len(EWMA_SPANS):
        raise ValueError(f"Expected {len(EWMA_SPANS)} EWMA states")
    engineered = np.empty(len(MODEL_FEATURE_COLUMNS), dtype=np.float32)
    engineered[: len(FEATURE_COLUMNS)] = features
    averages = []
    offset = len(FEATURE_COLUMNS)
    for span, average in zip(EWMA_SPANS, previous):
        average = selected.copy() if average is None else np.asarray(average, dtype=np.float32)
        if average.shape != (len(EWMA_FEATURES),):
            raise ValueError(f"Expected {len(EWMA_FEATURES)} values per EWMA state")
        average = average + np.float32(2.0 / (span + 1)) * (selected - average)
        engineered[offset : offset + len(EWMA_FEATURES)] = selected - average
        averages.append(average)
        offset += len(EWMA_FEATURES)
    return engineered, EWMAFeatureState(tuple(averages))


def engineer_sequence(features):
    """Append signed EWMA deviations, resetting at the sequence boundary.

    The EWMA is initialized from the first row. At each step it is updated with
    the current value before computing ``x_t - ewma_t``. Warm-up rows must be
    supplied so they establish causal history even when their output is later
    excluded from training or scoring.
    """
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or not len(features) or features.shape[1] != len(FEATURE_COLUMNS):
        raise ValueError(f"Expected nonempty features with shape [rows, {len(FEATURE_COLUMNS)}]")
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite raw features")
    selected = features[:, EWMA_INDICES]
    engineered = np.empty((len(features), len(MODEL_FEATURE_COLUMNS)), dtype=np.float32)
    engineered[:, : len(FEATURE_COLUMNS)] = features
    offset = len(FEATURE_COLUMNS)
    for span in EWMA_SPANS:
        alpha = np.float32(2.0 / (span + 1))
        average = selected[0].copy()
        deviations = engineered[:, offset : offset + len(EWMA_FEATURES)]
        deviations[0] = 0
        for step in range(1, len(features)):
            average += alpha * (selected[step] - average)
            deviations[step] = selected[step] - average
        offset += len(EWMA_FEATURES)
    return engineered
