"""Unit tests for preprocessing, feature engineering, model pipeline, and prediction."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.modeling import RetentionRatioRegressor
from src.predict import predict_with_interval
from src.preprocess import (
    DEFAULT_DATA_PATH,
    build_preprocessor,
    clean_data,
    engineer_features,
    infer_vehicle_type_and_brand,
    load_raw_data,
    prepare_features_and_target,
)


def test_load_and_clean_removes_duplicates_and_extreme_kms() -> None:
    raw = load_raw_data(DEFAULT_DATA_PATH)
    cleaned = clean_data(raw)
    assert len(cleaned) < len(raw)
    assert cleaned.duplicated().sum() == 0
    assert (cleaned["Driven_kms"] <= 300_000).all()


def test_infer_vehicle_type_and_brand_handles_cars_and_bikes() -> None:
    assert infer_vehicle_type_and_brand("Bajaj  ct 100") == ("Two-Wheeler", "Bajaj")
    assert infer_vehicle_type_and_brand("Honda Activa 4G") == ("Two-Wheeler", "Honda")
    assert infer_vehicle_type_and_brand("Royal Enfield Classic 350") == ("Two-Wheeler", "Royal Enfield")
    assert infer_vehicle_type_and_brand("swift") == ("Car", "Maruti Suzuki")
    assert infer_vehicle_type_and_brand("fortuner") == ("Car", "Toyota")
    assert infer_vehicle_type_and_brand("city") == ("Car", "Honda")


def test_engineer_features_adds_expected_columns() -> None:
    raw = load_raw_data(DEFAULT_DATA_PATH).head(5)
    engineered = engineer_features(raw, reference_year=2018)
    for col in ("Vehicle_Type", "Brand", "Vehicle_Age", "Kms_per_Year"):
        assert col in engineered.columns
    assert (engineered["Vehicle_Age"] >= 0).all()
    assert (engineered["Kms_per_Year"] >= 0).all()


def test_pipeline_handles_unseen_categories_and_returns_interval() -> None:
    cleaned = clean_data(load_raw_data(DEFAULT_DATA_PATH))
    X, y = prepare_features_and_target(cleaned)

    pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestRegressor(n_estimators=20, random_state=42)),
        ]
    )
    pipeline.fit(X, y)

    unseen_record = {
        "Car_Name": "Unknown EV Concept",
        "Year": 2017,
        "Present_Price": 12.0,
        "Driven_kms": 15_000,
        "Fuel_Type": "Electric",  # unseen category
        "Selling_type": "Dealer",
        "Transmission": "Automatic",
        "Owner": 0,
    }
    result = predict_with_interval(unseen_record, model=pipeline)
    assert np.isfinite(result["predicted_price_lakhs"])
    assert result["predicted_price_lakhs"] >= 0.0
    assert result["range_low_lakhs"] is not None
    assert result["range_high_lakhs"] is not None
    assert result["range_low_lakhs"] <= result["range_high_lakhs"]


def test_retention_ratio_regressor_scales_with_present_price() -> None:
    cleaned = clean_data(load_raw_data(DEFAULT_DATA_PATH))
    X, y = prepare_features_and_target(cleaned)

    model = RetentionRatioRegressor(
        regressor=Pipeline(
            [
                ("preprocess", build_preprocessor(scale_numeric=False)),
                ("model", RandomForestRegressor(n_estimators=30, random_state=42)),
            ]
        )
    )
    model.fit(X, y)

    luxury_record = {
        "Car_Name": "land cruiser",
        "Year": 2015,
        "Present_Price": 90.0,
        "Driven_kms": 25_000,
        "Fuel_Type": "Diesel",
        "Selling_type": "Dealer",
        "Transmission": "Automatic",
        "Owner": 0,
    }
    res = predict_with_interval(luxury_record, model=model)
    assert np.isfinite(res["predicted_price_lakhs"])
    assert res["predicted_price_lakhs"] > 35.0
    assert res["range_low_lakhs"] is not None
    assert res["range_high_lakhs"] is not None
    assert res["range_low_lakhs"] <= res["range_high_lakhs"]
