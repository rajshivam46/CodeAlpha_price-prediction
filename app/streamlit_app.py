"""Interactive Streamlit dashboard for used vehicle resale price prediction."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import RetentionRatioRegressor
from src.predict import DEFAULT_MODEL_PATH, load_model, predict_with_interval
from src.preprocess import (
    DEFAULT_DATA_PATH,
    REFERENCE_YEAR,
    build_preprocessor,
    clean_data,
    engineer_features,
    infer_vehicle_type_and_brand,
    load_raw_data,
    prepare_features_and_target,
)

METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
ASSETS_DIR = PROJECT_ROOT / "assets"
REPO_URL = "https://github.com/rajshivam46/CodeAlpha_price-prediction"

st.set_page_config(
    page_title="AutoValue AI · Vehicle Price Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Styling (translucent colors so it looks crisp in both Light & Dark themes)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
      .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
      }
      .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0ea5e9 100%);
        color: #f8fafc;
        padding: 1.6rem 2rem;
        border-radius: 18px;
        margin-bottom: 1.25rem;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.22);
      }
      .hero-title {
        font-size: 2rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
        color: #ffffff;
      }
      .hero-subtitle {
        font-size: 0.98rem;
        margin: 0 0 0.9rem 0;
        color: rgba(248, 250, 252, 0.88);
        line-height: 1.45;
      }
      .hero-card code {
        background: rgba(255, 255, 255, 0.18);
        color: #ffffff;
        padding: 0.1rem 0.4rem;
        border-radius: 6px;
        font-size: 0.88em;
      }
      .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
      }
      .hero-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #f8fafc;
      }
      .kpi-card {
        border: 1px solid rgba(148, 163, 184, 0.30);
        border-top: 4px solid #0ea5e9;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        background: rgba(148, 163, 184, 0.06);
        margin-bottom: 0.75rem;
      }
      .kpi-card.accent-emerald { border-top-color: #10b981; }
      .kpi-card.accent-violet  { border-top-color: #8b5cf6; }
      .kpi-card.accent-amber   { border-top-color: #f59e0b; }
      .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        opacity: 0.72;
        margin-bottom: 0.35rem;
        font-weight: 600;
      }
      .kpi-value {
        font-size: 1.6rem;
        font-weight: 800;
        line-height: 1.15;
        margin-bottom: 0.2rem;
      }
      .kpi-sub {
        font-size: 0.8rem;
        opacity: 0.72;
      }
      .sidebar-pill {
        padding: 0.65rem 0.85rem;
        border-radius: 12px;
        background: rgba(14, 165, 233, 0.12);
        border: 1px solid rgba(14, 165, 233, 0.35);
        font-size: 0.88rem;
        margin: 0.4rem 0 0.8rem 0;
      }
      .footer-note {
        text-align: center;
        font-size: 0.82rem;
        opacity: 0.7;
        margin-top: 2rem;
        padding-top: 1rem;
        border-top: 1px solid rgba(148, 163, 184, 0.25);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached Data & Model Loaders (lightweight, single-threaded)
# ---------------------------------------------------------------------------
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
def get_dataset() -> pd.DataFrame:
    """Load cleaned & feature-engineered dataset for charts and comparable listings."""
    df = engineer_features(clean_data(load_raw_data(DEFAULT_DATA_PATH)), reference_year=REFERENCE_YEAR)
    df["Retention_Pct"] = (df["Selling_Price"] / df["Present_Price"].clip(lower=0.01) * 100).clip(0, 120)
    return df


@st.cache_data
def get_metrics_summary() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def render_kpi_card(label: str, value: str, sub: str, accent: str = "") -> str:
    cls = f"kpi-card {accent}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def build_depreciation_curve(
    model: RetentionRatioRegressor | Pipeline,
    base_record: dict,
    selected_age: int,
) -> pd.DataFrame:
    """Simulate predicted resale price across vehicle ages 0..14 for the selected specs."""
    rows = []
    for age in range(0, 15):
        sim = dict(base_record)
        sim["Year"] = REFERENCE_YEAR - age
        sim["Driven_kms"] = int(max(1000, age * max(base_record["Driven_kms"] / max(selected_age, 1), 6000)))
        res = predict_with_interval(sim, model=model, reference_year=REFERENCE_YEAR)
        rows.append(
            {
                "Vehicle_Age": age,
                "Predicted": float(res["predicted_price_lakhs"]),
                "Low": float(res["range_low_lakhs"]) if res["range_low_lakhs"] is not None else float(res["predicted_price_lakhs"]),
                "High": float(res["range_high_lakhs"]) if res["range_high_lakhs"] is not None else float(res["predicted_price_lakhs"]),
                "Is_Selected": "Your Vehicle" if age == selected_age else "Projected Curve",
            }
        )
    return pd.DataFrame(rows)


def find_similar_vehicles(df: pd.DataFrame, record: dict, vehicle_type: str, top_n: int = 5) -> pd.DataFrame:
    """Return closest real listings in the dataset for sanity-checking the prediction."""
    subset = df[df["Vehicle_Type"] == vehicle_type].copy()
    if subset.empty:
        subset = df.copy()

    price_scale = max(float(subset["Present_Price"].std()), 1.0)
    age_val = max(0, REFERENCE_YEAR - record["Year"])
    subset["_dist"] = (
        ((subset["Present_Price"] - record["Present_Price"]) / price_scale) ** 2 * 2.5
        + ((subset["Vehicle_Age"] - age_val) / 4.0) ** 2
        + ((subset["Fuel_Type"] != record["Fuel_Type"]).astype(float) * 0.4)
        + ((subset["Transmission"] != record["Transmission"]).astype(float) * 0.25)
    )
    cols = [
        "Car_Name",
        "Brand",
        "Year",
        "Present_Price",
        "Selling_Price",
        "Driven_kms",
        "Fuel_Type",
        "Transmission",
        "Retention_Pct",
    ]
    return subset.sort_values("_dist").head(top_n)[cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Load Resources
# ---------------------------------------------------------------------------
model = get_model()
df = get_dataset()
metrics_summary = get_metrics_summary()
sample_names = sorted(df["Car_Name"].unique().tolist())

r2_badge = f"CV R² {metrics_summary['cv_comparison'][0]['cv_r2_mean']:.3f}" if metrics_summary else "Retention Ratio RF"
holdout_r2_badge = f"Holdout R² {metrics_summary['holdout_metrics']['r2']:.3f}" if metrics_summary else "Verified"

# ---------------------------------------------------------------------------
# Hero Banner
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="hero-card">
      <div class="hero-title">🚗 AutoValue AI · Vehicle Price Dashboard</div>
      <div class="hero-subtitle">
        Instant resale valuation for used cars &amp; two-wheelers powered by a scale-invariant
        <strong>Retention Ratio Random Forest</strong> (predicts <code>Selling_Price / Present_Price</code>).
      </div>
      <div class="badge-row">
        <span class="hero-badge">📦 {len(df)} Clean Vehicles</span>
        <span class="hero-badge">📅 Model Years 2003–{REFERENCE_YEAR}</span>
        <span class="hero-badge">🎯 {r2_badge}</span>
        <span class="hero-badge">✅ {holdout_r2_badge}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configure Vehicle")
    st.caption("Adjust specs to update valuation, depreciation curve, and market comparisons in real time.")

    default_idx = sample_names.index("swift") if "swift" in sample_names else 0
    car_name = st.selectbox("Vehicle Model", options=sample_names, index=default_idx)
    custom_name = st.text_input("Custom Name (optional)", value="", placeholder="e.g. Honda City VX")
    selected_name = custom_name.strip() or car_name

    inferred_type, inferred_brand = infer_vehicle_type_and_brand(selected_name)
    type_icon = "🚙" if inferred_type == "Car" else "🏍️"
    st.markdown(
        f'<div class="sidebar-pill">{type_icon} Detected: <strong>{inferred_brand}</strong> · {inferred_type}</div>',
        unsafe_allow_html=True,
    )

    year = st.slider("Manufacturing Year", min_value=2003, max_value=REFERENCE_YEAR, value=2015)
    present_price = st.number_input(
        "Ex-Showroom Price (₹ Lakhs)",
        min_value=0.1,
        max_value=120.0,
        value=6.5,
        step=0.25,
    )
    driven_kms = st.number_input(
        "Kilometers Driven",
        min_value=0,
        max_value=300_000,
        value=35_000,
        step=1_000,
    )

    col_s1, col_s2 = st.columns(2)
    fuel_type = col_s1.selectbox("Fuel Type", options=["Petrol", "Diesel", "CNG"])
    transmission = col_s2.selectbox("Transmission", options=["Manual", "Automatic"])

    col_s3, col_s4 = st.columns(2)
    selling_type = col_s3.selectbox("Seller", options=["Dealer", "Individual"])
    owner = col_s4.selectbox("Prev. Owners", options=[0, 1, 2, 3], index=0)

    st.divider()
    st.markdown(
        f"Reference dataset year: **`{REFERENCE_YEAR}`**  \n"
        f"[View Source on GitHub ↗]({REPO_URL})"
    )

# ---------------------------------------------------------------------------
# Live Prediction & Top KPI Cards
# ---------------------------------------------------------------------------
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
vehicle_age = max(0, REFERENCE_YEAR - year)
result = predict_with_interval(record, model=model, reference_year=REFERENCE_YEAR)

pred_price = float(result["predicted_price_lakhs"])
range_low = result["range_low_lakhs"]
range_high = result["range_high_lakhs"]
retention_pct = min(120.0, (pred_price / max(present_price, 0.01)) * 100.0)
depreciation_pct = max(0.0, 100.0 - retention_pct)
kms_per_year = driven_kms / max(vehicle_age, 1)

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    render_kpi_card(
        "Estimated Resale Price",
        f"₹ {pred_price:.2f} L",
        f"{selected_name} · {year} ({vehicle_age} yrs old)",
        accent="",
    ),
    unsafe_allow_html=True,
)
range_str = f"₹ {range_low:.2f} – {range_high:.2f} L" if range_low is not None and range_high is not None else "N/A"
k2.markdown(
    render_kpi_card(
        "Tree Price Range",
        range_str,
        "10th–90th pct · 400 trees",
        accent="accent-emerald",
    ),
    unsafe_allow_html=True,
)
k3.markdown(
    render_kpi_card(
        "Value Retained",
        f"{retention_pct:.1f}%",
        f"−{depreciation_pct:.1f}% total depreciation",
        accent="accent-violet",
    ),
    unsafe_allow_html=True,
)
k4.markdown(
    render_kpi_card(
        "Usage Intensity",
        f"{kms_per_year:,.0f} km/yr",
        f"{driven_kms:,} km · {fuel_type} · {transmission}",
        accent="accent-amber",
    ),
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Dashboard Tabs
# ---------------------------------------------------------------------------
tab_pred, tab_market, tab_bench, tab_plots = st.tabs(
    [
        "📊 Valuation & Depreciation",
        "🔍 Market Explorer",
        "🏆 Model Benchmarks",
        "🖼️ Diagnostic Plots",
    ]
)

with tab_pred:
    left, right = st.columns([1.35, 1])

    with left:
        st.subheader("Projected Depreciation Curve")
        st.caption("How resale value changes with age for your selected ex-showroom price, brand, and specs (shaded band = 10th–90th pct).")

        curve_df = build_depreciation_curve(model, record, vehicle_age)
        band = (
            alt.Chart(curve_df)
            .mark_area(opacity=0.20, color="#0ea5e9")
            .encode(
                x=alt.X("Vehicle_Age:Q", title="Vehicle Age (Years)", axis=alt.Axis(tickMinStep=1)),
                y=alt.Y("Low:Q", title="Estimated Resale Price (₹ Lakhs)"),
                y2="High:Q",
            )
        )
        line = (
            alt.Chart(curve_df)
            .mark_line(color="#0284c7", strokeWidth=3)
            .encode(
                x="Vehicle_Age:Q",
                y="Predicted:Q",
                tooltip=[
                    alt.Tooltip("Vehicle_Age:Q", title="Age (yrs)"),
                    alt.Tooltip("Predicted:Q", title="Predicted (₹ L)", format=".2f"),
                    alt.Tooltip("Low:Q", title="10th pct (₹ L)", format=".2f"),
                    alt.Tooltip("High:Q", title="90th pct (₹ L)", format=".2f"),
                ],
            )
        )
        selected_pt = (
            alt.Chart(curve_df[curve_df["Is_Selected"] == "Your Vehicle"])
            .mark_point(size=180, filled=True, color="#f59e0b", stroke="#ffffff", strokeWidth=2)
            .encode(
                x="Vehicle_Age:Q",
                y="Predicted:Q",
                tooltip=[
                    alt.Tooltip("Vehicle_Age:Q", title="Your Vehicle Age"),
                    alt.Tooltip("Predicted:Q", title="Estimate (₹ L)", format=".2f"),
                ],
            )
        )
        st.altair_chart((band + line + selected_pt).properties(height=360), use_container_width=True)

    with right:
        st.subheader("Closest Comparable Listings")
        st.caption(f"Top 5 real {inferred_type.lower()}s in the dataset closest to your specs.")
        comps = find_similar_vehicles(df, record, inferred_type, top_n=5)
        st.dataframe(
            comps.rename(
                columns={
                    "Car_Name": "Model",
                    "Present_Price": "Showroom (L)",
                    "Selling_Price": "Resale (L)",
                    "Driven_kms": "Kms",
                    "Fuel_Type": "Fuel",
                    "Retention_Pct": "Retained %",
                }
            ),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Showroom (L)": st.column_config.NumberColumn(format="₹ %.2f"),
                "Resale (L)": st.column_config.NumberColumn(format="₹ %.2f"),
                "Retained %": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.0f%%"),
            },
        )
        avg_comp_retention = float(comps["Retention_Pct"].mean())
        diff = retention_pct - avg_comp_retention
        st.info(
            f"Comparable average retention: **{avg_comp_retention:.1f}%** "
            f"(your estimate is **{diff:+.1f} pts** vs. similar listings)."
        )

with tab_market:
    f1, f2, f3 = st.columns([1, 1, 1.4])
    type_filter = f1.multiselect("Vehicle Type", options=sorted(df["Vehicle_Type"].unique()), default=sorted(df["Vehicle_Type"].unique()))
    fuel_filter = f2.multiselect("Fuel Type", options=sorted(df["Fuel_Type"].unique()), default=sorted(df["Fuel_Type"].unique()))
    year_range = f3.slider("Manufacturing Year Range", min_value=2003, max_value=REFERENCE_YEAR, value=(2003, REFERENCE_YEAR))

    filtered = df[
        df["Vehicle_Type"].isin(type_filter)
        & df["Fuel_Type"].isin(fuel_filter)
        & df["Year"].between(year_range[0], year_range[1])
    ]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matching Listings", f"{len(filtered)}")
    m2.metric("Median Resale", f"₹ {filtered['Selling_Price'].median():.2f} L" if not filtered.empty else "—")
    m3.metric("Avg Retention", f"{filtered['Retention_Pct'].mean():.1f}%" if not filtered.empty else "—")
    m4.metric("Unique Brands", f"{filtered['Brand'].nunique()}")

    c_left, c_right = st.columns(2)
    with c_left:
        st.subheader("Ex-Showroom vs Resale Price")
        if filtered.empty:
            st.warning("No vehicles match the selected filters.")
        else:
            scatter = (
                alt.Chart(filtered)
                .mark_circle(size=65, opacity=0.72)
                .encode(
                    x=alt.X("Present_Price:Q", title="Ex-Showroom Price (₹ Lakhs)"),
                    y=alt.Y("Selling_Price:Q", title="Actual Resale Price (₹ Lakhs)"),
                    color=alt.Color("Fuel_Type:N", title="Fuel"),
                    tooltip=[
                        "Car_Name",
                        "Brand",
                        "Year",
                        alt.Tooltip("Present_Price:Q", title="Showroom (L)", format=".2f"),
                        alt.Tooltip("Selling_Price:Q", title="Resale (L)", format=".2f"),
                        alt.Tooltip("Retention_Pct:Q", title="Retained %", format=".1f"),
                    ],
                )
            )
            user_point_df = pd.DataFrame(
                [
                    {
                        "Present_Price": present_price,
                        "Selling_Price": pred_price,
                        "Label": f"Your Estimate ({selected_name})",
                    }
                ]
            )
            user_marker = (
                alt.Chart(user_point_df)
                .mark_point(size=220, shape="diamond", filled=True, color="#f59e0b", stroke="#0f172a", strokeWidth=1.5)
                .encode(
                    x="Present_Price:Q",
                    y="Selling_Price:Q",
                    tooltip=[
                        "Label:N",
                        alt.Tooltip("Present_Price:Q", title="Showroom (L)", format=".2f"),
                        alt.Tooltip("Selling_Price:Q", title="Predicted (L)", format=".2f"),
                    ],
                )
            )
            st.altair_chart((scatter + user_marker).interactive().properties(height=360), use_container_width=True)

    with c_right:
        st.subheader("Average Value Retained by Brand")
        if not filtered.empty:
            brand_stats = (
                filtered.groupby("Brand", as_index=False)
                .agg(Avg_Retention=("Retention_Pct", "mean"), Count=("Car_Name", "count"), Avg_Price=("Selling_Price", "mean"))
                .sort_values("Avg_Retention", ascending=False)
            )
            bar = (
                alt.Chart(brand_stats)
                .mark_bar(cornerRadiusEnd=5)
                .encode(
                    x=alt.X("Avg_Retention:Q", title="Average Retention (%)", scale=alt.Scale(domain=[0, 100])),
                    y=alt.Y("Brand:N", sort="-x", title=None),
                    color=alt.Color("Avg_Retention:Q", scale=alt.Scale(scheme="blues"), legend=None),
                    tooltip=[
                        "Brand",
                        alt.Tooltip("Avg_Retention:Q", title="Avg Retained %", format=".1f"),
                        alt.Tooltip("Avg_Price:Q", title="Avg Resale (L)", format=".2f"),
                        alt.Tooltip("Count:Q", title="Listings"),
                    ],
                )
                .properties(height=360)
            )
            st.altair_chart(bar, use_container_width=True)

with tab_bench:
    if metrics_summary:
        st.subheader("Holdout Test Performance (20% Split)")
        m = metrics_summary["holdout_metrics"]
        b1, b2, b3, b4 = st.columns(4)
        b1.markdown(render_kpi_card("Holdout R²", f"{m['r2']:.3f}", "Variance explained", accent="accent-emerald"), unsafe_allow_html=True)
        b2.markdown(render_kpi_card("RMSE", f"{m['rmse']:.2f} L", "Root mean squared error", accent=""), unsafe_allow_html=True)
        b3.markdown(render_kpi_card("MAE", f"{m['mae']:.2f} L", "Mean absolute error", accent="accent-violet"), unsafe_allow_html=True)
        b4.markdown(render_kpi_card("MAPE", f"{m['mape'] * 100:.1f}%", "Mean absolute % error", accent="accent-amber"), unsafe_allow_html=True)

        cv_df = pd.DataFrame(metrics_summary["cv_comparison"])
        cv_df["Strategy"] = cv_df["model"].apply(lambda n: "Retention Ratio" if "Retention Ratio" in n else "Raw / Log Price")

        st.subheader("5-Fold Cross-Validation R² Across 9 Models")
        cv_chart = (
            alt.Chart(cv_df)
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                x=alt.X("cv_r2_mean:Q", title="Mean 5-Fold CV R²", scale=alt.Scale(domain=[0.7, 1.0])),
                y=alt.Y("model:N", sort="-x", title=None),
                color=alt.Color(
                    "Strategy:N",
                    scale=alt.Scale(domain=["Retention Ratio", "Raw / Log Price"], range=["#0ea5e9", "#94a3b8"]),
                ),
                tooltip=[
                    "model",
                    alt.Tooltip("cv_r2_mean:Q", title="CV R²", format=".3f"),
                    alt.Tooltip("cv_r2_std:Q", title="R² Std", format=".3f"),
                    alt.Tooltip("cv_rmse_mean:Q", title="CV RMSE (L)", format=".2f"),
                    alt.Tooltip("cv_mae_mean:Q", title="CV MAE (L)", format=".2f"),
                ],
            )
            .properties(height=340)
        )
        st.altair_chart(cv_chart, use_container_width=True)

        st.subheader("Detailed Comparison Table")
        st.dataframe(
            cv_df.drop(columns=["Strategy"]).rename(
                columns={
                    "model": "Model",
                    "cv_rmse_mean": "CV RMSE (L)",
                    "cv_rmse_std": "RMSE Std",
                    "cv_mae_mean": "CV MAE (L)",
                    "cv_r2_mean": "CV R²",
                    "cv_r2_std": "R² Std",
                }
            ),
            use_container_width=True,
            hide_index=True,
            column_config={
                "CV RMSE (L)": st.column_config.NumberColumn(format="%.3f"),
                "RMSE Std": st.column_config.NumberColumn(format="%.3f"),
                "CV MAE (L)": st.column_config.NumberColumn(format="%.3f"),
                "CV R²": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0, format="%.3f"),
                "R² Std": st.column_config.NumberColumn(format="%.3f"),
            },
        )
    else:
        st.info("No `models/metrics.json` found. Run `python -m src.train` to populate benchmark results.")

with tab_plots:
    plot_items = [
        ("Actual vs Predicted", "actual_vs_predicted.png", "All price tiers from ₹0.2 L scooters to ₹33 L SUVs align tightly along the ideal diagonal."),
        ("Residuals Distribution", "residuals.png", "Errors stay centered around zero with no extreme luxury-SUV bias."),
        ("Top 15 Feature Importances", "feature_importance.png", "Vehicle age, ex-showroom price, mileage, and fuel type drive resale retention."),
        ("Correlation Heatmap", "correlation_heatmap.png", "Present price and vehicle age exhibit the strongest linear relationships with selling price."),
    ]
    row1 = st.columns(2)
    row2 = st.columns(2)
    slots = [row1[0], row1[1], row2[0], row2[1]]
    found_any = False

    for slot, (title, filename, caption) in zip(slots, plot_items):
        path = ASSETS_DIR / filename
        if path.exists():
            found_any = True
            with slot:
                st.subheader(title)
                st.image(str(path), use_container_width=True)
                st.caption(caption)

    wide_path = ASSETS_DIR / "price_by_type_fuel.png"
    if wide_path.exists():
        found_any = True
        st.subheader("Selling Price by Vehicle Type & Fuel Type")
        st.image(str(wide_path), use_container_width=True)
        st.caption("Diesel cars command significantly higher resale prices than petrol cars and two-wheelers.")

    if not found_any:
        st.info("No saved charts found in `assets/`. Run `python -m src.train` to generate them.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="footer-note">
      Built with <strong>scikit-learn</strong>, <strong>Altair</strong> &amp; <strong>Streamlit</strong> ·
      <a href="{REPO_URL}" target="_blank">GitHub Repository</a> · MIT License
    </div>
    """,
    unsafe_allow_html=True,
)
