# 🚗 Used Vehicle Price Prediction

An end-to-end machine learning project that predicts the **resale selling price** (in INR Lakhs) of used cars and two-wheelers using a modular, leakage-safe `scikit-learn` pipeline, 5-fold cross-validation model comparison, hyperparameter tuning, saved evaluation plots, and an interactive Streamlit web app.

---

## ✨ What's Included

- **Relative, reproducible data loading** from `data/car_data.csv` (no hardcoded local paths)
- **Data cleaning & outlier handling** — normalizes whitespace, drops exact duplicates (2 rows), and filters extreme mileage outliers (`> 300,000` km)
- **Feature engineering** — infers `Vehicle_Type` (`Car` vs. `Two-Wheeler`) and normalized `Brand` from `Car_Name`, instead of one-hot encoding all 98 unique model names; adds `Vehicle_Age` and `Kms_per_Year`
- **Leakage-safe preprocessing** — `ColumnTransformer` + `Pipeline` with `OneHotEncoder(handle_unknown="ignore")` so unseen categories never crash inference
- **Model comparison (5-fold CV)** — benchmarks Linear Regression, Ridge, Decision Tree, Random Forest, and Gradient Boosting (with and without `log1p` target transform)
- **Hyperparameter tuning** — `RandomizedSearchCV` on `RandomForestRegressor`
- **Multiple metrics** — RMSE, MAE, MAPE, and R² saved to `models/metrics.json`
- **Saved charts** — correlation heatmap, price by type/fuel boxplot, actual vs. predicted, residuals, and top-15 feature importances in `assets/`
- **CLI + Streamlit app** — includes 10th–90th percentile uncertainty range across Random Forest trees
- **Automated testing & CI** — `pytest` suite run via GitHub Actions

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

> **Notes:** `CNG` (2 rows) and `Owner == 3` (1 row) are very sparse, and two-wheelers share the same file as cars (e.g., `Honda Activa 4G` at `0.51` L ex-showroom alongside `land cruiser` at `92.6` L).

---

## 🗂️ Project Structure

```text
CodeAlpha_price-prediction/
├── .github/workflows/ci.yml   # GitHub Actions pytest workflow
├── app/
│   └── streamlit_app.py       # Interactive Streamlit web app
├── assets/                    # Generated EDA & evaluation plots
├── data/
│   └── car_data.csv           # Dataset (301 rows)
├── models/                    # Saved pipeline & metrics.json (after training)
├── src/
│   ├── __init__.py
│   ├── preprocess.py          # Cleaning, feature engineering, ColumnTransformer
│   ├── train.py               # CV comparison, tuning, plots, joblib export
│   └── predict.py             # CLI & reusable inference with RF range
├── tests/
│   └── test_pipeline.py       # Unit tests for preprocessing & inference
├── .gitignore
├── LICENSE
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

## 📊 Results

Run `python -m src.train` to generate your local benchmark metrics in `models/metrics.json` and plots in `assets/`:

- `assets/correlation_heatmap.png`
- `assets/price_by_type_fuel.png`
- `assets/actual_vs_predicted.png`
- `assets/residuals.png`
- `assets/feature_importance.png`

---

## 🔮 Future Ideas

- Expand to a larger dataset (e.g., CarDekho ~8k rows with mileage, engine CC, max power, and seats)
- Add SHAP explanations for per-prediction feature contributions
- Expose a FastAPI endpoint with Pydantic validation and a `Dockerfile`
- Deploy the Streamlit app on Streamlit Community Cloud or Hugging Face Spaces

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
