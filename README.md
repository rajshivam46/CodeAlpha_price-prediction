# 🚗 Used Vehicle Price Prediction

[![CI](https://github.com/rajshivam46/CodeAlpha_price-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/rajshivam46/CodeAlpha_price-prediction/actions/workflows/ci.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://codealphaprice-prediction-8qogjvaiqngmywozrjluhw.streamlit.app)

**[Live Demo →](https://codealphaprice-prediction-8qogjvaiqngmywozrjluhw.streamlit.app)**

An end-to-end machine learning project that predicts the **resale selling price** (in INR Lakhs) of used cars and two-wheelers using a modular, leakage-safe `scikit-learn` pipeline, 5-fold cross-validation model comparison, hyperparameter tuning, saved evaluation plots, and an interactive Streamlit web app.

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
- **CLI + Streamlit app** — includes 10th–90th percentile uncertainty range across Random Forest trees
- **Automated testing & CI** — `pytest` suite, training check, and CLI prediction smoke test run on every push/PR via GitHub Actions

---

## 📊 Verified Results (from GitHub Actions CI)

### 5-Fold Cross-Validation Comparison (`298` clean rows)

| Model | CV RMSE (mean ± std) | CV MAE | CV R² (mean ± std) |
| --- | ---: | ---: | ---: |
| **Gradient Boosting** | **1.55 ± 0.95** | 0.75 | 0.880 ± 0.125 |
| **Gradient Boosting (Log Target)** | 1.58 ± 0.90 | **0.70** | **0.884 ± 0.098** |
| Decision Tree | 1.63 ± 0.69 | 0.88 | 0.884 ± 0.075 |
| Random Forest | 1.79 ± 1.15 | 0.83 | 0.832 ± 0.195 |
| Random Forest (Log Target) | 1.81 ± 1.16 | 0.80 | 0.833 ± 0.178 |
| Ridge | 1.88 ± 0.57 | 1.17 | 0.851 ± 0.061 |
| Linear Regression | 1.90 ± 0.60 | 1.19 | 0.847 ± 0.066 |

> **Key takeaways:**
> - **Gradient Boosting (Log Target)** achieves the lowest MAE (**0.70 L**) and highest R² (**0.884 ± 0.098**) across 5 folds, outperforming default Random Forest (RMSE `1.79`, R² `0.832`).
> - On the single 20% holdout split (`60` rows), the tuned Random Forest (`n_estimators=250`, `max_depth=8`, `min_samples_split=6`, `min_samples_leaf=1`, `max_features=1.0`) scored **RMSE `3.86` L**, **MAE `1.62` L**, **MAPE `44.0%`**, and **R² `0.450`**.
> - Inspecting the plots below explains why a single 60-row split swings so sharply: predictions below ~13 L hug the ideal line closely, while **a handful of high-value Toyota outliers** (including the single `land cruiser` at `92.6` L ex-showroom) dominate squared error and pull predictions for older sedans toward ~18 L. This highlights both why **5-fold CV is more trustworthy than a single split** and why **training on a larger dataset** (or predicting depreciation ratio `Selling_Price / Present_Price`) is the highest-impact next step.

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
