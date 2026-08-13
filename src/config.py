"""
Central configuration for the Steel Industry Energy Consumption project.
All paths, hyperparameters, and constants are defined here.
"""

import os
from pathlib import Path

# --- Project Paths -----------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_RAW = DATA_DIR / "raw"
DATA_PROCESSED = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PLOTS_DIR = OUTPUT_DIR / "plots"
REPORTS_DIR = OUTPUT_DIR / "reports"

# Create directories if they don't exist
for d in [DATA_RAW, DATA_PROCESSED, MODEL_DIR, OUTPUT_DIR, PLOTS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Dataset -----------------------------------------------------------------
RAW_CSV_FILENAME = "Steel_industry_data.csv"
RAW_CSV_PATH = DATA_RAW / RAW_CSV_FILENAME
CLEANED_PARQUET = DATA_PROCESSED / "cleaned.parquet"
FEATURES_PARQUET = DATA_PROCESSED / "features.parquet"

DATASET_URL = (
    "https://raw.githubusercontent.com/aniruddhachoudhury/"
    "Industrial-Energy-Consumption/master/Steel_industry_data.csv"
)
DATASET_URL_FALLBACK = (
    "https://zenodo.org/records/14022880/files/Steel_industry_data.csv?download=1"
)

# --- Preprocessing -----------------------------------------------------------
DATE_COLUMN = "date"
TARGET_COLUMN = "Usage_kWh"
IQR_MULTIPLIER = 1.5  # For outlier detection

# --- Feature Engineering -----------------------------------------------------
LAG_PERIODS = [1, 2, 4]          # 15-min, 30-min, 60-min lags
ROLLING_WINDOW = 4                # 1-hour rolling window (4 x 15 min)

# --- K-Means Clustering -----------------------------------------------------
K_RANGE = range(2, 11)            # Test k from 2 to 10
RANDOM_STATE = 42

# --- Random Forest Regression -----------------------------------------------
RF_N_ESTIMATORS = 300
RF_MAX_DEPTH = 15
RF_MIN_SAMPLES_SPLIT = 5
RF_RANDOM_STATE = 42
TEST_SIZE = 0.20                  # 80/20 chronological split

# --- Anomaly Detection ------------------------------------------------------
ANOMALY_PERCENTILE = 95           # Centroid-distance threshold
ISOLATION_FOREST_CONTAMINATION = 0.05

# --- Segmented Reports ------------------------------------------------------
SHIFT_BINS = {
    "Night Shift":     (0, 6),
    "Morning Shift":   (6, 14),
    "Afternoon Shift": (14, 22),
    "Late Night":      (22, 24),
}

LOAD_TYPES = ["Light_Load", "Medium_Load", "Maximum_Load"]

# --- Dashboard ---------------------------------------------------------------
STREAMLIT_PAGE_TITLE = "Steel Industry Energy Consumption Dashboard"
STREAMLIT_PAGE_ICON = "[ENERGY]"
STREAMLIT_LAYOUT = "wide"

# --- Color Palette -----------------------------------------------------------
COLORS = {
    "primary":    "#6366f1",   # Indigo
    "secondary":  "#8b5cf6",   # Violet
    "accent":     "#06b6d4",   # Cyan
    "success":    "#10b981",   # Emerald
    "warning":    "#f59e0b",   # Amber
    "danger":     "#ef4444",   # Red
    "bg_dark":    "#0f172a",   # Slate-900
    "bg_card":    "#1e293b",   # Slate-800
    "text":       "#e2e8f0",   # Slate-200
    "text_muted": "#94a3b8",   # Slate-400
}

CLUSTER_COLORS = [
    "#6366f1", "#06b6d4", "#10b981", "#f59e0b",
    "#ef4444", "#8b5cf6", "#ec4899", "#14b8a6",
    "#f97316", "#a855f7",
]
