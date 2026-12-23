"""Custom scikit-learn wrapper for scale-invariant resale retention ratio prediction."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline


class RetentionRatioRegressor(RegressorMixin, BaseEstimator):
    """Predict selling price as a fraction (retention ratio) of Present_Price.

    Predicting ``Selling_Price / Present_Price`` instead of raw lakhs prevents
    extreme luxury vehicles (e.g. a 92.6 L Land Cruiser) from distorting tree
    splits for lower-priced cars and two-wheelers.
    """

    def __init__(self, regressor: Pipeline | BaseEstimator | None = None, price_col: str = "Present_Price"):
        self.regressor = regressor
        self.price_col = price_col

    def _extract_prices(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame) or self.price_col not in X.columns:
            raise ValueError(f"Input X must be a DataFrame containing '{self.price_col}'.")
        prices = np.asarray(X[self.price_col], dtype=float)
        return np.clip(prices, 1e-6, None)

    def fit(self, X: pd.DataFrame, y: pd.Series | np.ndarray) -> "RetentionRatioRegressor":
        prices = self._extract_prices(X)
        y_arr = np.asarray(y, dtype=float)
        y_ratio = np.clip(y_arr / prices, 0.0, 1.5)

        base = self.regressor if self.regressor is not None else RandomForestRegressor(random_state=42)
        self.regressor_ = clone(base)
        self.regressor_.fit(X, y_ratio)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prices = self._extract_prices(X)
        ratio_pred = self.regressor_.predict(X)
        return np.clip(ratio_pred * prices, 0.0, None)

    def predict_interval(
        self,
        X: pd.DataFrame,
        *,
        low_pct: float = 10.0,
        high_pct: float = 90.0,
    ) -> tuple[float | None, float | None]:
        """Return percentile price interval when wrapping a RandomForestRegressor Pipeline."""
        if not isinstance(self.regressor_, Pipeline):
            return None, None

        estimator = self.regressor_.named_steps.get("model")
        if not isinstance(estimator, RandomForestRegressor):
            return None, None

        prices = self._extract_prices(X)
        X_transformed = self.regressor_.named_steps["preprocess"].transform(X)
        tree_ratios = np.array([tree.predict(X_transformed)[0] for tree in estimator.estimators_])
        tree_prices = np.clip(tree_ratios * float(prices[0]), 0.0, None)
        return float(np.percentile(tree_prices, low_pct)), float(np.percentile(tree_prices, high_pct))
