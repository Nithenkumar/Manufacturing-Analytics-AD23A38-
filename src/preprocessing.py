"""
Preprocessing -- Cleaning, encoding, outlier handling for the Steel Industry dataset.
"""

import pandas as pd
import numpy as np

from src.config import (
    DATE_COLUMN,
    TARGET_COLUMN,
    IQR_MULTIPLIER,
    CLEANED_PARQUET,
)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to snake_case and strip whitespace."""
    df = df.copy()
    rename_map = {}
    for col in df.columns:
        new_name = (
            col.strip()
            .replace(" ", "_")
            .replace(".", "_")
            .replace("(", "")
            .replace(")", "")
        )
        rename_map[col] = new_name
    df.rename(columns=rename_map, inplace=True)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    n_removed = n_before - len(df)
    if n_removed > 0:
        print(f"[CLEAN]  Removed {n_removed} duplicate rows")
    else:
        print("[OK] No duplicate rows found")
    return df


def parse_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract time-based features from the date column."""
    df = df.copy()

    if DATE_COLUMN in df.columns:
        df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], dayfirst=True, errors="coerce")
        df["hour"] = df[DATE_COLUMN].dt.hour
        df["minute"] = df[DATE_COLUMN].dt.minute
        df["month"] = df[DATE_COLUMN].dt.month
        df["day"] = df[DATE_COLUMN].dt.day
        df["day_of_year"] = df[DATE_COLUMN].dt.dayofyear
        df["week_of_year"] = df[DATE_COLUMN].dt.isocalendar().week.astype(int)
    else:
        # Derive hour from NSM (Number of Seconds from Midnight)
        if "NSM" in df.columns:
            df["hour"] = (df["NSM"] // 3600).astype(int)
            df["minute"] = ((df["NSM"] % 3600) // 60).astype(int)

    return df


def detect_outliers_iqr(df: pd.DataFrame, column: str = TARGET_COLUMN) -> pd.DataFrame:
    """Flag outliers using the IQR method (flag, don't remove)."""
    df = df.copy()
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - IQR_MULTIPLIER * IQR
    upper = Q3 + IQR_MULTIPLIER * IQR

    df["is_outlier"] = (df[column] < lower) | (df[column] > upper)
    n_outliers = df["is_outlier"].sum()
    print(f"[DETECT] Outliers detected ({column}): {n_outliers} ({n_outliers/len(df)*100:.1f}%)")
    print(f"   IQR bounds: [{lower:.2f}, {upper:.2f}]")

    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical variables."""
    df = df.copy()

    # Label encode WeekStatus
    if "WeekStatus" in df.columns:
        df["week_status_encoded"] = (df["WeekStatus"] == "Weekday").astype(int)

    # Label encode Day_of_week
    if "Day_of_week" in df.columns:
        day_map = {
            "Monday": 0, "Tuesday": 1, "Wednesday": 2,
            "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6,
        }
        df["day_of_week_encoded"] = df["Day_of_week"].map(day_map)

    # One-hot encode Load_Type
    if "Load_Type" in df.columns:
        load_dummies = pd.get_dummies(df["Load_Type"], prefix="load_type")
        # Ensure consistent column names
        load_dummies.columns = [c.replace(" ", "_") for c in load_dummies.columns]
        df = pd.concat([df, load_dummies], axis=1)

    return df


def preprocess(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Run the full preprocessing pipeline."""
    print("\n" + "="*60)
    print("[TOOL] PREPROCESSING PIPELINE")
    print("="*60)

    df = standardize_columns(df)
    df = remove_duplicates(df)
    df = parse_datetime_features(df)
    df = detect_outliers_iqr(df)
    df = encode_categoricals(df)

    print(f"[OK] Preprocessing complete -- {len(df):,} rows, {len(df.columns)} columns")

    if save:
        CLEANED_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(CLEANED_PARQUET, index=False)
        print(f"[SAVE] Saved to {CLEANED_PARQUET}")

    return df
