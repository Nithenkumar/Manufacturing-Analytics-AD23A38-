"""
Segmented Reports -- Time-of-day and Load-Type aggregated analysis.
"""

import pandas as pd
import numpy as np

from src.config import (
    TARGET_COLUMN,
    SHIFT_BINS,
    REPORTS_DIR,
)


def assign_shift(hour: int) -> str:
    """Map an hour to a shift name."""
    for shift_name, (start, end) in SHIFT_BINS.items():
        if start <= hour < end:
            return shift_name
    return "Unknown"


def build_shift_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add a 'shift' column based on hour."""
    df = df.copy()
    if "hour" in df.columns:
        df["shift"] = df["hour"].apply(assign_shift)
    return df


def get_load_type_column(df: pd.DataFrame) -> str:
    """Find the original Load_Type column or reconstruct from dummies."""
    if "Load_Type" in df.columns:
        return "Load_Type"

    # Reconstruct from one-hot columns
    load_cols = [c for c in df.columns if c.startswith("load_type_")]
    if load_cols:
        df["Load_Type_reconstructed"] = "Unknown"
        for lc in load_cols:
            name = lc.replace("load_type_", "").replace("_", " ")
            df.loc[df[lc] == 1, "Load_Type_reconstructed"] = name
        return "Load_Type_reconstructed"

    return None


def shift_report(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate consumption and CO2 by shift."""
    co2_col = None
    for col in df.columns:
        if "co2" in col.lower() and "per" not in col.lower():
            co2_col = col
            break

    agg_dict = {
        TARGET_COLUMN: ["mean", "sum", "std", "count"],
    }
    if co2_col:
        agg_dict[co2_col] = ["mean", "sum"]

    report = df.groupby("shift").agg(agg_dict)
    report.columns = ["_".join(col).strip("_") for col in report.columns]

    # Add percentage contributions
    total_usage = df[TARGET_COLUMN].sum()
    report[f"{TARGET_COLUMN}_pct_of_total"] = (
        report[f"{TARGET_COLUMN}_sum"] / total_usage * 100
    ).round(1)

    if co2_col:
        total_co2 = df[co2_col].sum()
        report[f"{co2_col}_pct_of_total"] = (
            report[f"{co2_col}_sum"] / total_co2 * 100
        ).round(1)

    return report


def load_type_report(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate consumption and CO2 by Load Type."""
    load_col = get_load_type_column(df)
    if load_col is None:
        print("[WARN]  No Load_Type column found, skipping load-type report")
        return pd.DataFrame()

    co2_col = None
    for col in df.columns:
        if "co2" in col.lower() and "per" not in col.lower():
            co2_col = col
            break

    agg_dict = {
        TARGET_COLUMN: ["mean", "sum", "std", "count"],
    }
    if co2_col:
        agg_dict[co2_col] = ["mean", "sum"]

    report = df.groupby(load_col).agg(agg_dict)
    report.columns = ["_".join(col).strip("_") for col in report.columns]

    total_usage = df[TARGET_COLUMN].sum()
    report[f"{TARGET_COLUMN}_pct_of_total"] = (
        report[f"{TARGET_COLUMN}_sum"] / total_usage * 100
    ).round(1)

    if co2_col:
        total_co2 = df[co2_col].sum()
        report[f"{co2_col}_pct_of_total"] = (
            report[f"{co2_col}_sum"] / total_co2 * 100
        ).round(1)

    return report


def shift_x_load_pivot(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot table: Shift x Load_Type -> mean Usage_kWh."""
    load_col = get_load_type_column(df)
    if load_col is None:
        return pd.DataFrame()

    pivot = pd.pivot_table(
        df, values=TARGET_COLUMN, index="shift", columns=load_col,
        aggfunc="mean"
    )
    return pivot


def generate_segmented_reports(df: pd.DataFrame, save: bool = True) -> dict:
    """Generate all segmented reports."""
    print("\n" + "="*60)
    print("[REPORT] SEGMENTED REPORTS")
    print("="*60)

    df = build_shift_column(df)

    reports = {}

    # Shift report
    s_report = shift_report(df)
    reports["shift"] = s_report
    print("\n[CHART] Shift Report:")
    print(s_report.to_string())

    # Load type report
    l_report = load_type_report(df)
    reports["load_type"] = l_report
    if not l_report.empty:
        print("\n[CHART] Load Type Report:")
        print(l_report.to_string())

    # Pivot
    pivot = shift_x_load_pivot(df)
    reports["pivot"] = pivot
    if not pivot.empty:
        print("\n[CHART] Shift x Load Type Pivot (Mean Usage kWh):")
        print(pivot.round(2).to_string())

    if save:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        s_report.to_csv(REPORTS_DIR / "shift_report.csv")
        if not l_report.empty:
            l_report.to_csv(REPORTS_DIR / "load_type_report.csv")
        if not pivot.empty:
            pivot.to_csv(REPORTS_DIR / "shift_load_pivot.csv")
        print(f"\n[SAVE] Saved reports -> {REPORTS_DIR}")

    return reports
