"""
Data Loader -- Downloads and loads the UCI Steel Industry Energy Consumption dataset.
"""

import pandas as pd
from pathlib import Path

from src.config import (
    RAW_CSV_PATH,
    DATE_COLUMN,
)


def download_dataset(force: bool = False) -> Path:
    """Download the Steel Industry dataset CSV if not already present."""
    if RAW_CSV_PATH.exists() and not force:
        print(f"[OK] Dataset already exists at {RAW_CSV_PATH}")
        return RAW_CSV_PATH

    RAW_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Primary: use ucimlrepo package
    try:
        print("[DOWNLOAD] Fetching dataset via ucimlrepo (UCI ML Repository)...")
        from ucimlrepo import fetch_ucirepo
        dataset = fetch_ucirepo(id=851)
        df = dataset.data.original
        df.to_csv(RAW_CSV_PATH, index=False)
        print(f"[OK] Dataset saved to {RAW_CSV_PATH} ({len(df):,} rows)")
        return RAW_CSV_PATH
    except Exception as e:
        print(f"[WARN] ucimlrepo failed: {e}")

    # Fallback: try HTTP download
    try:
        import requests
        urls = [
            "https://archive.ics.uci.edu/static/public/851/data.csv",
        ]
        for url in urls:
            try:
                print(f"[DOWNLOAD] Trying {url[:60]}...")
                response = requests.get(url, timeout=60)
                response.raise_for_status()
                RAW_CSV_PATH.write_bytes(response.content)
                print(f"[OK] Dataset saved to {RAW_CSV_PATH}")
                return RAW_CSV_PATH
            except Exception as e2:
                print(f"[WARN] Failed: {e2}")
    except ImportError:
        pass

    raise RuntimeError(
        f"Could not download the dataset. "
        f"Please download it manually and place it at: {RAW_CSV_PATH}"
    )


def load_raw_data() -> pd.DataFrame:
    """Load the raw CSV into a DataFrame with basic dtype parsing."""
    if not RAW_CSV_PATH.exists():
        download_dataset()

    df = pd.read_csv(RAW_CSV_PATH)

    # Attempt to parse the date column
    if DATE_COLUMN in df.columns:
        df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], dayfirst=True, errors="coerce")

    return df


def profile_data(df: pd.DataFrame) -> dict:
    """Generate a quick data profile summary."""
    profile = {
        "shape": df.shape,
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "total_nulls": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().to_dict(),
    }

    print(f"\n{'='*60}")
    print(f"DATA PROFILE")
    print(f"{'='*60}")
    print(f"  Shape:          {profile['shape'][0]:,} rows x {profile['shape'][1]} columns")
    print(f"  Total Nulls:    {profile['total_nulls']}")
    print(f"  Duplicate Rows: {profile['duplicate_rows']}")
    print(f"  Columns:        {', '.join(profile['columns'])}")
    print(f"{'='*60}\n")

    return profile
