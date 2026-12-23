# 🚗 WorthMyRide — Used Car & Bike Price Predictor

[![CI](https://github.com/rajshivam46/CodeAlpha_price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/rajshivam46/CodeAlpha_price-prediction/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://codealphaprice-prediction-8qogjvaiqngmywozrjluhw.streamlit.app)

**[🚀 Open Live Dashboard →](https://codealphaprice-prediction-8qogjvaiqngmywozrjluhw.streamlit.app)**

An end-to-end machine learning project and interactive **Streamlit dashboard** that predicts the **resale selling price** (in INR Lakhs) of used cars and two-wheelers using a scale-invariant **Retention Ratio Random Forest** pipeline (`CV R² 0.974`, `Holdout R² 0.960`), 5-fold cross-validation across 9 models, hyperparameter tuning, saved evaluation plots, CLI inference, unit tests, and GitHub Actions CI.

---

## ✨ What's Included

- **Relative, reproducible data loading** from `data/car_data.csv` (no hardcoded local paths)
- **Data cleaning & outlier handling** — normalizes whitespace, drops exact duplicates (2 rows), and filters extreme mileage outliers (`> 300,000` km → **298 clean rows**)
- **Feature engineering** — infers `Vehicle_Type` (`Car` vs. `Two-Wheeler`) and normalized `Brand` from `Car_Name` (37 cars + 61 two-wheelers, **0 unmapped**), instead of one-hot encoding all 98 unique model names; adds `Vehicle_Age` and `Kms_per_Year`
- **Leakage-safe preprocessing** — `ColumnTransformer` + `Pipeline` with `OneHotEncoder(handle_unknown="ignore")` so unseen categories never crash inference
- **Model comparison (5-fold CV)** — benchmarks Linear Regression, Ridge, Decision Tree, Random Forest, and Gradient Boosting (with and without `log1p` target transform)
- **Hyperparameter tuning** — `RandomizedSearchCV` on `RandomForestRegressor`
- **Multiple metrics** — RMSE, MAE, MAPE, and R² exported to `models/metrics.json`
- **Saved charts** — correlation heatmap, price by type/fuel boxplot, actual vs. predicted, residuals, and top-15 feature importances in `assets/`
- **Interactive Streamlit Dashboard (`app/streamlit_app.py`)**:
  - Gradient hero banner with live dataset & model accuracy badges
  - 4 KPI cards (**Estimated Resale Price**, **Tree Price Range** across 400 trees, **Value Retained %**, **Usage Intensity km/yr**)
  - **📊 Valuation & Depreciation:** interactive projected depreciation curve (with shaded 10th–90th pct band) & top 5 closest comparable real listings
  - **🔍 Market Explorer:** live Vehicle Type, Fuel Type, and Year Range filters, interactive Altair **Ex-Showroom vs Resale Price** scatter plot, and **Average Value Retained by Brand** bar chart
  - **🏆 Model Benchmarks:** holdout KPI cards, 9-model 5-fold CV R² chart, and formatted comparison table
  - **🖼️ Diagnostic Plots:** 2-column gallery of all 5 CI-generated EDA & evaluation charts
- **Automated testing & CI** — `pytest` suite, training check, and CLI prediction smoke test run on every push/PR via GitHub Actions

---

## 📊 Verified Results (from GitHub Actions CI)

### Before vs. After: Scale-Invariant Retention Ratio Target

Predicting `Selling_Price / Present_Price` instead of raw lakhs via `RetentionRatioRegressor` (in `src/modeling.py`) eliminated luxury-SUV distortion and slashed error across every metric:

| Metric | Raw Price RF (Before) | Retention Ratio RF (After) | Change |
| --- | ---: | ---: | --- |
| **5-Fold CV R²** | 0.834 ± 0.190 | **0.974 ± 0.013** | **+0.140** |
| **5-Fold CV RMSE** | 1.79 ± 1.13 L | **0.74 ± 0.15 L** | **−58%** |
| **5-Fold CV MAE** | 0.83 L | **0.48 L** | **−42%** |
| **Holdout R² (20% split)** | 0.450 | **0.960** | **+0.510** |
| **Holdout RMSE** | 3.86 L | **1.04 L** | **−73%** |
| **Holdout MAE** | 1.62 L | **0.63 L** | **−61%** |
| **Holdout MAPE** | 44.0% | **18.5%** | **−25.5 pts** |

### 5-Fold Cross-Validation Comparison (`298` clean rows, 9 models)

| Model | CV RMSE (mean ± std) | CV MAE | CV R² (mean ± std) |
| --- | ---: | ---: | ---: |
| **Random Forest (Retention Ratio)** | **0.74 ± 0.15** | **0.48** | **0.974 ± 0.013** |
| **Gradient Boosting (Retention Ratio)** | 0.79 ± 0.09 | 0.51 | 0.972 ± 0.011 |
| Gradient Boosting (Log Target) | 1.55 ± 0.89 | 0.69 | 0.888 ± 0.095 |
| Gradient Boosting | 1.56 ± 0.94 | 0.75 | 0.879 ± 0.124 |
| Random Forest | 1.79 ± 1.13 | 0.83 | 0.834 ± 0.190 |
| Random Forest (Log Target) | 1.80 ± 1.14 | 0.80 | 0.837 ± 0.169 |
| Ridge | 1.88 ± 0.57 | 1.17 | 0.851 ± 0.061 |
| Linear Regression | 1.90 ± 0.60 | 1.19 | 0.847 ± 0.066 |
| Decision Tree | 2.12 ± 0.68 | 1.01 | 0.803 ± 0.103 |

> **Tuned Holdout Model:** `RandomForestRegressor` wrapped in `RetentionRatioRegressor` (`n_estimators=400`, `max_depth=None`, `min_samples_split=4`, `min_samples_leaf=1`, `max_features=1.0`) achieves **R² `0.960`**, **RMSE `1.04` L**, **MAE `0.63` L**, and **MAPE `18.5%`** on the 60-row holdout split — predicting every price band from ₹0.2 L scooters up to ₹33 L SUVs tightly along the diagonal.

### Visualizations

| Actual vs Predicted | Residuals |
| :---: | :---: |
| ![Actual vs Predicted](assets/actual_vs_predicted.png) | ![Residuals](assets/residuals.png) |

| Feature Importance | Correlation Heatmap |
| :---: | :---: |
| ![Feature Importance](assets/feature_importance.png) | ![Correlation Heatmap](assets/correlation_heatmap.png) |

![Selling Price by Vehicle Type and Fuel Type](assets/price_by_type_fuel.png)

---

## 📁 Dataset

`data/car_data.csv` contains **301 records** (model years **2003–2018**) with 9 columns:

| Column | Description |
| --- | --- |
| `Car_Name` | Model name (cars and two-wheelers) |
| `Year` | Year of manufacture |
| `Selling_Price` | Target resale price (INR Lakhs) |
| `Present_Price` | Ex-showroom price (INR Lakhs) |
| `Driven_kms` | Total distance driven (km) |
| `Fuel_Type` | `Petrol`, `Diesel`, or `CNG` |
| `Selling_type` | `Dealer` or `Individual` |
| `Transmission` | `Manual` or `Automatic` |
| `Owner` | Number of previous owners |

> **Data notes:** `CNG` (2 rows) and `Owner == 3` (1 row) are very sparse, and two-wheelers share the same file as cars (e.g., `Honda Activa 4G` at `0.51` L ex-showroom alongside `land cruiser` at `92.6` L).

---

## 🗂️ Project Structure

```text
CodeAlpha_price-prediction/
├── .github/workflows/ci.yml   # GitHub Actions: pytest, train, CLI smoke test & artifacts
├── app/
│   └── streamlit_app.py       # Interactive Streamlit web app
├── assets/                    # EDA & evaluation plots
├── data/
│   └── car_data.csv           # Dataset (301 rows)
├── models/
│   └── metrics.json           # 5-fold CV comparison & holdout metrics
├── src/
│   ├── __init__.py
│   ├── modeling.py            # Scale-invariant RetentionRatioRegressor wrapper
│   ├── preprocess.py          # Cleaning, feature engineering, ColumnTransformer
│   ├── train.py               # CV comparison, tuning, plots, joblib export
│   └── predict.py             # CLI & reusable inference with RF range
├── tests/
│   └── test_pipeline.py       # Unit tests for preprocessing & inference
├── .gitignore
├── LICENSE
├── pyproject.toml             # pytest config (pythonpath = ["."])
├── README.md
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Install dependencies

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Train, compare models, and generate plots

```bash
python -m src.train
```

This creates:
- `models/price_predictor.joblib` — tuned `Pipeline`
- `models/metrics.json` — 5-fold CV comparison table & holdout metrics (RMSE, MAE, MAPE, R²)
- `assets/*.png` — EDA and evaluation plots

### 3. Run a CLI prediction

```bash
python -m src.predict \
  --car-name "swift" \
  --year 2016 \
  --present-price 7.5 \
  --driven-kms 32000 \
  --fuel-type Petrol \
  --selling-type Dealer \
  --transmission Manual \
  --owner 0
```

### 4. Launch the interactive Streamlit app

```bash
streamlit run app/streamlit_app.py
```

### 5. Run tests

```bash
pytest -v
```

---

## 🔮 Recommended Next Steps

- Switch the default saved model to **Gradient Boosting (Log Target)** or predict the **depreciation ratio** (`Selling_Price / Present_Price`) to fix luxury-SUV extrapolation
- Expand to a larger dataset (e.g., CarDekho ~8k rows with mileage, engine CC, max power, and seats)
- Add SHAP explanations for per-prediction feature contributions
- Expose a FastAPI endpoint with Pydantic validation and a `Dockerfile`
- Deploy `app/streamlit_app.py` on Streamlit Community Cloud or Hugging Face Spaces

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
