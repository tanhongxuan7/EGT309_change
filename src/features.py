"""Clean the raw readings and engineer model features (see README section 8).

``ReadingFeatures`` is a scikit-learn transformer, so statistics such as the temperature median
are learned from the training split in ``fit`` and then applied unchanged to the test split in
``transform``. This prevents information from the test set leaking into the features.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.validation import check_is_fitted

from .config import FEATURE_SETS
from .ingest import CATEGORICAL_DERIVED, NUMERIC_DERIVED, SENSORS


class ReadingFeatures(TransformerMixin, BaseEstimator):
    """Turn raw readings into model features.

    Every feature set gets the cleaned sensor readings plus:

    - ``vibration`` as an absolute value (negative readings are a sign error)
    - ``temperature`` with missing values replaced by the training median
    - ``temperature_missing``: 1 where temperature was imputed
    - ``temp_above_<t>`` / ``vibration_above_<v>``: 1 above the configured thresholds, where the
      EDA shows the maintenance rate jumps to 100%

    The ``"all"`` feature set also keeps the leaky derived columns (one-hot encoding
    ``failure_type``) and is meant for comparison only.

    Parameters
    ----------
    feature_set:
        ``"sensor"`` (leakage-free) or ``"all"``.
    temperature_threshold:
        Temperature (deg C) above which ``temp_above_<t>`` is 1.
    vibration_threshold:
        Absolute vibration (mm/s) above which ``vibration_above_<v>`` is 1.
    """

    def __init__(
        self,
        feature_set: str = "sensor",
        temperature_threshold: float = 90.0,
        vibration_threshold: float = 80.0,
    ):
        self.feature_set = feature_set
        self.temperature_threshold = temperature_threshold
        self.vibration_threshold = vibration_threshold

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> ReadingFeatures:
        """Learn the temperature median (and the failure-type categories for ``"all"``)."""
        if self.feature_set not in FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {', '.join(FEATURE_SETS)}; got {self.feature_set!r}."
            )
        median = X["temperature"].median()
        if pd.isna(median):
            raise ValueError("Training data must contain at least one temperature reading.")
        self.temperature_median_ = median

        self.failure_encoder_ = None
        if self.feature_set == "all":
            self.failure_encoder_ = OneHotEncoder(
                handle_unknown="ignore", sparse_output=False, dtype=int
            ).fit(X[list(CATEGORICAL_DERIVED)])
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return the engineered features for ``X`` using the statistics learned in ``fit``."""
        check_is_fitted(self, "temperature_median_")
        features = self._sensor_features(X)
        if self.failure_encoder_ is not None:
            features = self._add_derived_features(features, X)
        return features

    def _sensor_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Clean the sensor columns and add the missing-value and threshold indicators."""
        features = X.loc[:, list(SENSORS)].copy()
        features["temperature_missing"] = features["temperature"].isna().astype(int)
        features["temperature"] = features["temperature"].fillna(self.temperature_median_)
        features["vibration"] = features["vibration"].abs()

        temperature_flag = f"temp_above_{self.temperature_threshold:g}"
        vibration_flag = f"vibration_above_{self.vibration_threshold:g}"
        features[temperature_flag] = (
            features["temperature"] > self.temperature_threshold
        ).astype(int)
        features[vibration_flag] = (features["vibration"] > self.vibration_threshold).astype(int)
        return features

    def _add_derived_features(self, features: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
        """Append the leaky derived columns, one-hot encoding the categorical ones."""
        features = features.copy()
        for column in NUMERIC_DERIVED:
            features[column] = X[column]
        encoded = self.failure_encoder_.transform(X[list(CATEGORICAL_DERIVED)])
        features[self.failure_encoder_.get_feature_names_out()] = encoded
        return features
