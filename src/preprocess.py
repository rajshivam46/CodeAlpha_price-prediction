"""Data loading, cleaning, feature engineering, and preprocessing pipelines."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "car_data.csv"
REFERENCE_YEAR = 2018  # Dataset covers model years 2003-2018

TARGET_COL = "Selling_Price"
REQUIRED_RAW_COLS = [
    "Car_Name",
    "Year",
    "Present_Price",
    "Driven_kms",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Owner",
]

NUMERIC_FEATURES = [
    "Present_Price",
    "Driven_kms",
    "Owner",
    "Vehicle_Age",
    "Kms_per_Year",
]
CATEGORICAL_FEATURES = [
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Vehicle_Type",
    "Brand",
]

_TWO_WHEELER_PREFIXES = (
    "activa",
    "bajaj",
    "hero",
    "hyosung",
    "ktm",
    "mahindra mojo",
    "royal enfield",
    "suzuki access",
    "tvs",
    "um renegade",
    "yamaha",
)

_CAR_BRAND_MAP = {
    "800": "Maruti Suzuki",
    "alto": "Maruti Suzuki",
    "baleno": "Maruti Suzuki",
    "ciaz": "Maruti Suzuki",
    "dzire": "Maruti Suzuki",
    "ertiga": "Maruti Suzuki",
    "ignis": "Maruti Suzuki",
    "omni": "Maruti Suzuki",
    "ritz": "Maruti Suzuki",
    "s cross": "Maruti Suzuki",
    "swift": "Maruti Suzuki",
    "sx4": "Maruti Suzuki",
    "vitara": "Maruti Suzuki",
    "wagon": "Maruti Suzuki",
    "creta": "Hyundai",
    "elantra": "Hyundai",
    "eon": "Hyundai",
    "grand i10": "Hyundai",
    "i10": "Hyundai",
    "i20": "Hyundai",
    "verna": "Hyundai",
    "xcent": "Hyundai",
    "camry": "Toyota",
    "corolla": "Toyota",
    "etios": "Toyota",
    "fortuner": "Toyota",
    "innova": "Toyota",
    "land cruiser": "Toyota",
    "amaze": "Honda",
    "brio": "Honda",
    "city": "Honda",
    "jazz": "Honda",
}

_TWO_WHEELER_BRAND_MAP = {
    "activa": "Honda",
    "bajaj": "Bajaj",
    "hero": "Hero",
    "honda": "Honda",
    "hyosung": "Hyosung",
    "ktm": "KTM",
    "mahindra": "Mahindra",
    "royal enfield": "Royal Enfield",
    "suzuki": "Suzuki",
    "tvs": "TVS",
    "um": "UM",
    "yamaha": "Yamaha",
}


def normalize_text(value: str) -> str:
    """Collapse repeated whitespace and strip leading/trailing spaces."""
    return re.sub(r"\s+", " ", str(value)).strip()


def infer_vehicle_type_and_brand(car_name: str) -> tuple[str, str]:
    """Infer coarse vehicle type ('Car' or 'Two-Wheeler') and normalized brand."""
    cleaned = normalize_text(car_name).lower()

    if cleaned.startswith(_TWO_WHEELER_PREFIXES) or (
        cleaned.startswith("honda ")
        and not any(cleaned.startswith(f"honda {m}") for m in ("amaze", "brio", "city", "jazz"))
    ):
        for prefix, brand in _TWO_WHEELER_BRAND_MAP.items():
            if cleaned.startswith(prefix):
                return "Two-Wheeler", brand
        return "Two-Wheeler", "Other"

    for prefix, brand in _CAR_BRAND_MAP.items():
        if cleaned.startswith(prefix):
            return "Car", brand

    return "Car", "Other"


def load_raw_data(data_path: Path | str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset from CSV."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def clean_data(
    df: pd.DataFrame,
    *,
    drop_duplicates: bool = True,
    max_kms: int | None = 300_000,
) -> pd.DataFrame:
    """Clean raw vehicle records by normalizing strings, deduplicating, and filtering extreme outliers."""
    cleaned = df.copy()
    cleaned["Car_Name"] = cleaned["Car_Name"].map(normalize_text)
    for col in ("Fuel_Type", "Selling_type", "Transmission"):
        cleaned[col] = cleaned[col].map(normalize_text)

    if drop_duplicates:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    if max_kms is not None:
        cleaned = cleaned.loc[cleaned["Driven_kms"] <= max_kms].reset_index(drop=True)

    return cleaned


def engineer_features(
    df: pd.DataFrame,
    reference_year: int = REFERENCE_YEAR,
) -> pd.DataFrame:
    """Create domain features from cleaned raw columns."""
    out = df.copy()
    out["Car_Name"] = out["Car_Name"].map(normalize_text)

    inferred = out["Car_Name"].map(infer_vehicle_type_and_brand)
    out["Vehicle_Type"] = inferred.map(lambda pair: pair[0])
    out["Brand"] = inferred.map(lambda pair: pair[1])

    out["Vehicle_Age"] = (reference_year - out["Year"]).clip(lower=0)
    out["Kms_per_Year"] = out["Driven_kms"] / np.maximum(out["Vehicle_Age"], 1)

    return out


def prepare_features_and_target(
    df: pd.DataFrame,
    reference_year: int = REFERENCE_YEAR,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return engineered feature matrix X and target series y."""
    engineered = engineer_features(df, reference_year=reference_year)
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return engineered[feature_cols], engineered[TARGET_COL].astype(float)


def build_preprocessor(*, scale_numeric: bool = False) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer with unknown-category handling."""
    numeric_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=numeric_steps), NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
