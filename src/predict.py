"""Run vehicle selling price predictions using the saved pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.modeling import RetentionRatioRegressor
from src.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROJECT_ROOT,
    REFERENCE_YEAR,
    engineer_features,
)

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "price_predictor.joblib"


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the persisted scikit-learn Pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {path}. Run `python -m src.train` first."
        )
    return joblib.load(path)


def _prepare_single_input(record: dict[str, Any], reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    df = pd.DataFrame([record])
    engineered = engineer_features(df, reference_year=reference_year)
    return engineered[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def predict_with_interval(
    record: dict[str, Any],
    *,
    model: RetentionRatioRegressor | Pipeline | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
    reference_year: int = REFERENCE_YEAR,
) -> dict[str, float | None]:
    """Predict selling price (in INR lakhs) with an optional 10th-90th percentile RF range."""
    pipeline = model if model is not None else load_model(model_path)
    X_input = _prepare_single_input(record, reference_year=reference_year)

    point_pred = float(max(0.0, pipeline.predict(X_input)[0]))
    low_pred: float | None = None
    high_pred: float | None = None

    if hasattr(pipeline, "predict_interval"):
        low_pred, high_pred = pipeline.predict_interval(X_input, low_pct=10.0, high_pct=90.0)
    elif hasattr(pipeline, "named_steps"):
        estimator = pipeline.named_steps.get("model")
        is_log_target = isinstance(estimator, TransformedTargetRegressor)
        base_estimator = estimator.regressor_ if is_log_target else estimator

        if isinstance(base_estimator, RandomForestRegressor):
            X_transformed = pipeline.named_steps["preprocess"].transform(X_input)
            tree_preds = np.array([tree.predict(X_transformed)[0] for tree in base_estimator.estimators_])
            if is_log_target:
                tree_preds = np.expm1(tree_preds)
            tree_preds = np.clip(tree_preds, 0.0, None)
            low_pred = float(np.percentile(tree_preds, 10))
            high_pred = float(np.percentile(tree_preds, 90))

    return {
        "predicted_price_lakhs": round(point_pred, 2),
        "range_low_lakhs": round(low_pred, 2) if low_pred is not None else None,
        "range_high_lakhs": round(high_pred, 2) if high_pred is not None else None,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict used vehicle selling price (INR Lakhs).")
    parser.add_argument("--car-name", required=True, help="Vehicle name, e.g. 'swift' or 'Royal Enfield Classic 350'")
    parser.add_argument("--year", type=int, required=True, help="Manufacturing year, e.g. 2016")
    parser.add_argument("--present-price", type=float, required=True, help="Current ex-showroom price (INR Lakhs)")
    parser.add_argument("--driven-kms", type=int, required=True, help="Kilometers driven")
    parser.add_argument("--fuel-type", choices=["Petrol", "Diesel", "CNG"], required=True)
    parser.add_argument("--selling-type", choices=["Dealer", "Individual"], required=True)
    parser.add_argument("--transmission", choices=["Manual", "Automatic"], required=True)
    parser.add_argument("--owner", type=int, default=0, help="Number of previous owners")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Path to joblib model file")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    record = {
        "Car_Name": args.car_name,
        "Year": args.year,
        "Present_Price": args.present_price,
        "Driven_kms": args.driven_kms,
        "Fuel_Type": args.fuel_type,
        "Selling_type": args.selling_type,
        "Transmission": args.transmission,
        "Owner": args.owner,
    }
    result = predict_with_interval(record, model_path=args.model_path)
    print(f"Estimated Selling Price: Rs. {result['predicted_price_lakhs']:.2f} lakhs")
    if result["range_low_lakhs"] is not None and result["range_high_lakhs"] is not None:
        print(
            f"Typical Range (10th-90th pct): "
            f"Rs. {result['range_low_lakhs']:.2f} - {result['range_high_lakhs']:.2f} lakhs"
        )


if __name__ == "__main__":
    main()
