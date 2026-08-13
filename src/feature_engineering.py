"""
Feature Engineering -- Derived features for the energy consumption model.
"""

import pandas as pd
import numpy as np

from src.config import (
    TARGET_COLUMN,
    LAG_PERIODS,
    ROLLING_WINDOW,
    FEATURES_PARQUET,
)


def add_cyclical_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add sin/cos encoding for hour and NSM so midnight <-> 23:59 are adjacent."""
    df = df.copy()

    if "hour" in df.columns:
        df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    if "NSM" in df.columns:
        max_nsm = 86400  # seconds in a day
        df["nsm_sin"] = np.sin(2 * np.pi * df["NSM"] / max_nsm)
        df["nsm_cos"] = np.cos(2 * np.pi * df["NSM"] / max_nsm)

    if "month" in df.columns:
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lagged values of the target variable, backfilling initial NaNs."""
    df = df.copy()
    for lag in LAG_PERIODS:
        col = f"usage_lag_{lag}"
        df[col] = df[TARGET_COLUMN].shift(lag)
        # Backfill the initial NaN values with the first valid value
        df[col] = df[col].bfill()
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add rolling mean and std of the target variable."""
    df = df.copy()
    df[f"usage_rolling_mean_{ROLLING_WINDOW}"] = (
        df[TARGET_COLUMN].rolling(window=ROLLING_WINDOW, min_periods=1).mean()
    )
    df[f"usage_rolling_std_{ROLLING_WINDOW}"] = (
        df[TARGET_COLUMN].rolling(window=ROLLING_WINDOW, min_periods=1).std()
    )
    # Fill any remaining NaN in rolling std (first row has std=NaN with 1 value)
    df[f"usage_rolling_std_{ROLLING_WINDOW}"] = df[f"usage_rolling_std_{ROLLING_WINDOW}"].fillna(0)
    return df


def add_power_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute apparent power and reactive-to-active power ratio."""
    df = df.copy()

    # Identify reactive power columns
    lagging_col = None
    leading_col = None
    for col in df.columns:
        if "lagging" in col.lower() and "reactive" in col.lower() and "power_factor" not in col.lower():
            lagging_col = col
        if "leading" in col.lower() and "reactive" in col.lower() and "power_factor" not in col.lower():
            leading_col = col

    if lagging_col and leading_col:
        # Total reactive power
        df["total_reactive_power"] = df[lagging_col] + df[leading_col]

        # Apparent power: sqrt(active^2 + reactive^2)
        df["apparent_power"] = np.sqrt(
            df[TARGET_COLUMN] ** 2 + df["total_reactive_power"] ** 2
        )

        # Reactive-to-active ratio
        df["reactive_to_active_ratio"] = np.where(
            df[TARGET_COLUMN] > 0,
            df["total_reactive_power"] / df[TARGET_COLUMN],
            0,
        )

    return df


def add_emissions_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute CO2-per-kWh emissions intensity."""
    df = df.copy()

    co2_col = None
    for col in df.columns:
        if "co2" in col.lower() or "CO2" in col:
            co2_col = col
            break

    if co2_col and TARGET_COLUMN in df.columns:
        df["co2_per_kwh"] = np.where(
            df[TARGET_COLUMN] > 0,
            df[co2_col] / df[TARGET_COLUMN],
            0,
        )

    return df


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create interaction features: Load_Type x Hour."""
    df = df.copy()

    load_cols = [c for c in df.columns if c.startswith("load_type_")]
    if load_cols and "hour" in df.columns:
        for lc in load_cols:
            df[f"{lc}_x_hour"] = df[lc] * df["hour"]

    return df


def engineer_features(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Run the full feature engineering pipeline."""
    print("\n" + "="*60)
    print("[ENGINE]  FEATURE ENGINEERING PIPELINE")
    print("="*60)

    df = add_cyclical_time_features(df)
    print("  [OK] Cyclical time features (sin/cos for hour, NSM, month)")

    df = add_lag_features(df)
    print(f"  [OK] Lag features (periods: {LAG_PERIODS})")

    df = add_rolling_features(df)
    print(f"  [OK] Rolling features (window: {ROLLING_WINDOW})")

    df = add_power_features(df)
    print("  [OK] Power features (apparent power, reactive/active ratio)")

    df = add_emissions_features(df)
    print("  [OK] Emissions features (CO2 per kWh)")

    df = add_interaction_features(df)
    print("  [OK] Interaction features (Load_Type x Hour)")

    # Verify no NaN values remain (lag/rolling features are now backfilled)
    nan_count = int(df.isna().sum().sum())
    if nan_count > 0:
        # Fill any stragglers with 0
        df = df.fillna(0)
        print(f"  [CLEAN] Filled {nan_count} remaining NaN values with 0")

    print(f"[OK] Feature engineering complete -- {len(df):,} rows, {len(df.columns)} columns")

    if save:
        FEATURES_PARQUET.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(FEATURES_PARQUET, index=False)
        print(f"[SAVE] Saved to {FEATURES_PARQUET}")

    return df
