"""Train, cross-validate, compare, tune, and export vehicle price prediction models."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.modeling import RetentionRatioRegressor
from src.preprocess import (
    DEFAULT_DATA_PATH,
    PROJECT_ROOT,
    REFERENCE_YEAR,
    build_preprocessor,
    clean_data,
    engineer_features,
    load_raw_data,
    prepare_features_and_target,
)

ASSETS_DIR = PROJECT_ROOT / "assets"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "price_predictor.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"


def _make_candidates() -> dict[str, BaseEstimator | Pipeline]:
    return {
        "Linear Regression": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=True)),
                ("model", LinearRegression()),
            ]
        ),
        "Ridge": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=True)),
                ("model", Ridge(alpha=1.0)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                ("model", DecisionTreeRegressor(random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1)),
            ]
        ),
        "Random Forest (Log Target)": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    TransformedTargetRegressor(
                        regressor=RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        ),
        "Random Forest (Retention Ratio)": RetentionRatioRegressor(
            regressor=Pipeline(
                [
                    ("preprocess", build_preprocessor(scale_numeric=False)),
                    ("model", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=1)),
                ]
            )
        ),
        "Gradient Boosting": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                ("model", GradientBoostingRegressor(random_state=42)),
            ]
        ),
        "Gradient Boosting (Log Target)": Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                (
                    "model",
                    TransformedTargetRegressor(
                        regressor=GradientBoostingRegressor(random_state=42),
                        func=np.log1p,
                        inverse_func=np.expm1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting (Retention Ratio)": RetentionRatioRegressor(
            regressor=Pipeline(
                [
                    ("preprocess", build_preprocessor(scale_numeric=False)),
                    ("model", GradientBoostingRegressor(random_state=42)),
                ]
            )
        ),
    }


def evaluate_models_cv(X: pd.DataFrame, y: pd.Series, n_splits: int = 5) -> pd.DataFrame:
    """Run K-fold cross-validation across candidate models and return a sorted summary table."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }

    rows = []
    for name, pipeline in _make_candidates().items():
        scores = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append(
            {
                "model": name,
                "cv_rmse_mean": float(-scores["test_rmse"].mean()),
                "cv_rmse_std": float(scores["test_rmse"].std()),
                "cv_mae_mean": float(-scores["test_mae"].mean()),
                "cv_r2_mean": float(scores["test_r2"].mean()),
                "cv_r2_std": float(scores["test_r2"].std()),
            }
        )

    return pd.DataFrame(rows).sort_values("cv_rmse_mean").reset_index(drop=True)


def tune_random_forest(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[RetentionRatioRegressor, dict]:
    """Tune a scale-invariant RetentionRatio RandomForest pipeline with RandomizedSearchCV."""
    inner_pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestRegressor(random_state=42, n_jobs=1)),
        ]
    )
    wrapper = RetentionRatioRegressor(regressor=inner_pipeline)
    param_distributions = {
        "regressor__model__n_estimators": [150, 250, 400, 600],
        "regressor__model__max_depth": [None, 8, 12, 16, 24],
        "regressor__model__min_samples_split": [2, 4, 6],
        "regressor__model__min_samples_leaf": [1, 2, 3],
        "regressor__model__max_features": [1.0, "sqrt", 0.7],
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    search = RandomizedSearchCV(
        wrapper,
        param_distributions=param_distributions,
        n_iter=25,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def save_eda_plots(df_raw: pd.DataFrame) -> None:
    """Generate and save exploratory data analysis charts."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    df = engineer_features(clean_data(df_raw))
    sns.set_theme(style="whitegrid")

    # Correlation heatmap for numeric columns
    num_cols = ["Selling_Price", "Present_Price", "Driven_kms", "Vehicle_Age", "Kms_per_Year", "Owner"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # Selling price distribution by vehicle type
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="Vehicle_Type", y="Selling_Price", hue="Fuel_Type")
    plt.title("Selling Price by Vehicle Type and Fuel Type")
    plt.ylabel("Selling Price (INR Lakhs)")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "price_by_type_fuel.png", dpi=150)
    plt.close()


def save_evaluation_plots(model, X_test: pd.DataFrame, y_test: pd.Series, y_pred: np.ndarray) -> None:
    """Generate and save model evaluation and feature importance charts."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # Actual vs Predicted
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, y_pred, alpha=0.7, edgecolors="k", linewidths=0.4)
    low = min(float(y_test.min()), float(y_pred.min()))
    high = max(float(y_test.max()), float(y_pred.max()))
    plt.plot([low, high], [low, high], color="crimson", linestyle="--", label="Ideal Fit")
    plt.xlabel("Actual Selling Price (Lakhs)")
    plt.ylabel("Predicted Selling Price (Lakhs)")
    plt.title("Actual vs Predicted Selling Prices (Retention Ratio RF)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    # Residual plot
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred, residuals, alpha=0.7, edgecolors="k", linewidths=0.4)
    plt.axhline(0, color="crimson", linestyle="--")
    plt.xlabel("Predicted Selling Price (Lakhs)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residuals vs Predicted Prices (Retention Ratio RF)")
    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "residuals.png", dpi=150)
    plt.close()

    # Feature importance (top 15)
    inner = model.regressor_ if isinstance(model, RetentionRatioRegressor) else model
    estimator = inner.named_steps["model"]
    if isinstance(estimator, TransformedTargetRegressor):
        estimator = estimator.regressor_
    if hasattr(estimator, "feature_importances_"):
        feature_names = inner.named_steps["preprocess"].get_feature_names_out()
        importances = pd.Series(estimator.feature_importances_, index=feature_names)
        top = importances.sort_values(ascending=True).tail(15)
        plt.figure(figsize=(9, 6))
        top.plot(kind="barh")
        plt.title("Top 15 Feature Importances (Retention Ratio RF)")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(ASSETS_DIR / "feature_importance.png", dpi=150)
        plt.close()


def train_and_save(data_path: Path | str = DEFAULT_DATA_PATH) -> dict:
    """End-to-end training pipeline: clean, compare models, tune, evaluate, and save artifacts."""
    df_raw = load_raw_data(data_path)
    df_clean = clean_data(df_raw)
    X, y = prepare_features_and_target(df_clean, reference_year=REFERENCE_YEAR)

    print(f"Loaded {len(df_raw)} rows -> {len(df_clean)} rows after deduplication & outlier filtering.")
    save_eda_plots(df_raw)

    cv_results = evaluate_models_cv(X, y, n_splits=5)
    print("\n5-Fold Cross-Validation Comparison:")
    print(cv_results.to_string(index=False))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    best_model, best_params = tune_random_forest(X_train, y_train)
    y_pred = best_model.predict(X_test)

    holdout_metrics = {
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "mape": float(mean_absolute_percentage_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }

    print("\nTuned Random Forest Holdout Metrics (20% split):")
    for metric, value in holdout_metrics.items():
        print(f"  {metric.upper()}: {value:.4f}")

    save_evaluation_plots(best_model, X_test, y_test, y_pred)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    summary = {
        "reference_year": REFERENCE_YEAR,
        "rows_raw": int(len(df_raw)),
        "rows_clean": int(len(df_clean)),
        "best_model": "Tuned RandomForestRegressor (Retention Ratio)",
        "best_params": best_params,
        "holdout_metrics": holdout_metrics,
        "cv_comparison": cv_results.to_dict(orient="records"),
    }
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nSaved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved plots to {ASSETS_DIR}")
    return summary


if __name__ == "__main__":
    train_and_save()
