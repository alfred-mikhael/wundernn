"""Two LightGBM regressors with shared causal feature engineering."""
from pathlib import Path

import lightgbm as lgb
import numpy as np

from models.lightgbm_features import MODEL_FEATURE_COLUMNS, engineer_sequence, engineer_step
from utils import TARGET_COLUMNS


class LightGBMRegressor:
    def __init__(self, boosters):
        self.boosters = tuple(boosters)
        if len(self.boosters) != len(TARGET_COLUMNS):
            raise ValueError("Expected one booster per target, in t0/t1 order")
        if any(model.feature_name() != MODEL_FEATURE_COLUMNS for model in self.boosters):
            raise ValueError("Booster feature order does not match LightGBM features")

    def predict(self, features, threads=1):
        """Predict from an already-engineered feature matrix."""
        features = np.asarray(features, dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != len(MODEL_FEATURE_COLUMNS):
            raise ValueError(
                f"Expected features with shape [rows, {len(MODEL_FEATURE_COLUMNS)}]"
            )
        if not np.isfinite(features).all():
            raise ValueError("Nonfinite features")
        predictions = np.column_stack([
            model.predict(features, num_threads=threads) for model in self.boosters
        ]).astype(np.float32)
        if not np.isfinite(predictions).all():
            raise FloatingPointError("LightGBM produced nonfinite predictions")
        return predictions

    def predict_sequence(self, features, threads=1):
        """Engineer and predict one complete sequence, including warm-up rows."""
        return self.predict(engineer_sequence(features), threads)

    def predict_step(self, features, state=None, threads=1):
        """Predict one row and return causal EWMA state for the next callback."""
        engineered, state = engineer_step(features, state)
        return self.predict(engineered[None], threads)[0], state

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        return cls([lgb.Booster(model_file=str(directory / f"{target}.txt"))
                    for target in TARGET_COLUMNS])
