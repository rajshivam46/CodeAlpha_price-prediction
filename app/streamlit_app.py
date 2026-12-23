"""Interactive Streamlit web app for used vehicle price prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from src.modeling import RetentionRatioRegressor
from src.predict import DEFAULT_MODEL_PATH, load_model, predict_with_interval
from src.preprocess import (
    DEFAULT_DATA_PATH,
    REFERENCE_YEAR,
    build_preprocessor,
    clean_data,
    infer_vehicle_type_and_brand,
    load_raw_data,
    prepare_features_and_target,
)

METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
ASSETS_DIR = PROJECT_ROOT / "assets"

st.set_page_config(page_title="Used Vehicle Price Predictor", page_icon="🚗", layout="wide")


@st.cache_resource
def get_model() -> RetentionRatioRegressor | Pipeline:
    """Load persisted model if available, otherwise fit a single-threaded retention-ratio RF in <1s."""
    if DEFAULT_MODEL_PATH.exists():
        return load_model(DEFAULT_MODEL_PATH)

    df_clean = clean_data(load_raw_data(DEFAULT_DATA_PATH))
    X, y = prepare_features_and_target(df_clean, reference_year=REFERENCE_YEAR)

    inner_pipeline = Pipeline(
        [
            ("preprocess", build_preprocessor(scale_numeric=False)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=400,
                    max_depth=None,
                    min_samples_split=4,
                    min_samples_leaf=1,
                    max_features=1.0,
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )
    model = RetentionRatioRegressor(regressor=inner_pipeline)
    model.fit(X, y)
    return model


@st.cache_data
def get_sample_names() -> list[str]:
    df = clean_data(load_raw_data(DEFAULT_DATA_PATH))
    return sorted(df["Car_Name"].unique().tolist())


st.title("🚗 Used Vehicle Price Predictor")
st.caption(
    f"Predict resale value (in INR Lakhs) for cars and two-wheelers using a tuned scikit-learn "
    f"Random Forest pipeline (dataset reference year: {REFERENCE_YEAR})."
)

model = get_model()
sample_names = get_sample_names()

with st.sidebar:
    st.header("Vehicle Details")
    car_name = st.selectbox("Vehicle Name (or choose closest match)", options=sample_names, index=sample_names.index("swift") if "swift" in sample_names else 0)
    custom_name = st.text_input("Optional custom model name (overrides dropdown)", value="")
    selected_name = custom_name.strip() or car_name

    inferred_type, inferred_brand = infer_vehicle_type_and_brand(selected_name)
    st.info(f"Detected: **{inferred_brand}** · **{inferred_type}**")

    year = st.slider("Manufacturing Year", min_value=2003, max_value=REFERENCE_YEAR, value=2015)
    present_price = st.number_input("Current Ex-Showroom Price (INR Lakhs)", min_value=0.1, max_value=120.0, value=6.5, step=0.25)
    driven_kms = st.number_input("Kilometers Driven", min_value=0, max_value=300_000, value=35_000, step=1_000)
    fuel_type = st.selectbox("Fuel Type", options=["Petrol", "Diesel", "CNG"])
    selling_type = st.selectbox("Seller Type", options=["Dealer", "Individual"])
    transmission = st.selectbox("Transmission", options=["Manual", "Automatic"])
    owner = st.selectbox("Previous Owners", options=[0, 1, 2, 3], index=0)

    predict_clicked = st.button("Estimate Resale Price", type="primary", use_container_width=True)

record = {
    "Car_Name": selected_name,
    "Year": year,
    "Present_Price": present_price,
    "Driven_kms": driven_kms,
    "Fuel_Type": fuel_type,
    "Selling_type": selling_type,
    "Transmission": transmission,
    "Owner": owner,
}

result = predict_with_interval(record, model=model, reference_year=REFERENCE_YEAR)

col1, col2, col3 = st.columns(3)
col1.metric("Estimated Price", f"₹ {result['predicted_price_lakhs']:.2f} L")
if result["range_low_lakhs"] is not None and result["range_high_lakhs"] is not None:
    col2.metric("Tree Range (10th–90th pct)", f"₹ {result['range_low_lakhs']:.2f} – {result['range_high_lakhs']:.2f} L")
depreciation_pct = max(0.0, (1.0 - result["predicted_price_lakhs"] / max(present_price, 0.01)) * 100)
col3.metric("Estimated Depreciation", f"{depreciation_pct:.1f}%")

if predict_clicked:
    st.success(f"Estimate updated for **{selected_name}** ({year}).")

tab_metrics, tab_plots = st.tabs(["Model Metrics", "EDA & Evaluation Charts"])

with tab_metrics:
    if METRICS_PATH.exists():
        summary = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
        st.subheader("Holdout Test Performance (20% Split)")
        m = summary["holdout_metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("R²", f"{m['r2']:.3f}")
        c2.metric("RMSE", f"{m['rmse']:.2f} L")
        c3.metric("MAE", f"{m['mae']:.2f} L")
        c4.metric("MAPE", f"{m['mape'] * 100:.1f}%")

        st.subheader("5-Fold Cross-Validation Comparison")
        cv_df = pd.DataFrame(summary["cv_comparison"])
        st.dataframe(cv_df, use_container_width=True, hide_index=True)
    else:
        st.info("No `models/metrics.json` found. Run `python -m src.train` to populate model metrics.")

with tab_plots:
    plot_files = [
        ("Actual vs Predicted", "actual_vs_predicted.png"),
        ("Residuals", "residuals.png"),
        ("Feature Importance", "feature_importance.png"),
        ("Correlation Heatmap", "correlation_heatmap.png"),
        ("Price by Vehicle & Fuel Type", "price_by_type_fuel.png"),
    ]
    found_any = False
    for title, filename in plot_files:
        path = ASSETS_DIR / filename
        if path.exists():
            found_any = True
            st.subheader(title)
            st.image(str(path), use_container_width=True)
    if not found_any:
        st.info("No saved charts found in `assets/`. Run `python -m src.train` to generate them.")
