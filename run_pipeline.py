"""
Main pipeline orchestrator.
Steps 1-5 run in this process.
Steps 6-8 run in a child subprocess to avoid memory segfault on Python 3.13 Windows
when combining a large RF model with IsolationForest in the same heap.
"""
import os, sys, subprocess, gc
os.environ['LOKY_MAX_CPU_COUNT'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import joblib

print("PRE-IMPORT", flush=True)
from src.data_loader import download_dataset, load_raw_data, profile_data
from src.preprocessing import preprocess
from src.feature_engineering import engineer_features
from src.clustering import run_clustering, get_clustering_features
from src.regression import train_random_forest
print("All imports done.\n", flush=True)

from src.config import MODEL_DIR, DATA_PROCESSED

# ── STEP 1 ────────────────────────────────────────────────────────
print("STEP 1: Loading data...", flush=True)
download_dataset()
df_raw = load_raw_data()
profile_data(df_raw)

# ── STEP 2 ────────────────────────────────────────────────────────
print("STEP 2: Preprocessing...", flush=True)
df_clean = preprocess(df_raw)
del df_raw; gc.collect()

# ── STEP 3 ────────────────────────────────────────────────────────
print("STEP 3: Feature engineering...", flush=True)
df_features = engineer_features(df_clean)
del df_clean; gc.collect()

# ── STEP 4 ────────────────────────────────────────────────────────
print("STEP 4: Clustering...", flush=True)
df_clustered = run_clustering(df_features)
del df_features; gc.collect()
df_clustered.to_parquet(DATA_PROCESSED / "clustered.parquet", index=False)
del df_clustered; gc.collect()
print("  [SAVE] Clustered parquet saved", flush=True)

# ── STEP 5 ────────────────────────────────────────────────────────
print("STEP 5: Random Forest...", flush=True)
df_for_rf = pd.read_parquet(DATA_PROCESSED / "clustered.parquet")
rf_result = train_random_forest(df_for_rf)
rf_test_metrics = rf_result["test_metrics"]
del rf_result, df_for_rf; gc.collect()
print("  [OK] RF done", flush=True)

# ── STEPS 6-8: Run in a separate child process ────────────────────
print("\nSpawning subprocess for Steps 6-8...", flush=True)
env = os.environ.copy()
env['LOKY_MAX_CPU_COUNT'] = '1'
env['OMP_NUM_THREADS'] = '1'
env['OPENBLAS_NUM_THREADS'] = '1'
env['MKL_NUM_THREADS'] = '1'

child = subprocess.run(
    [sys.executable, str(os.path.abspath("run_steps_6_8.py"))],
    capture_output=False,   # Let child print directly to our stdout
    text=True,
    cwd=str(os.path.abspath(".")),
    timeout=600,
    env=env,
)

if child.returncode != 0:
    print(f"\n[ERROR] Steps 6-8 subprocess failed with code {child.returncode}", flush=True)
    sys.exit(1)

# ── KPI Summary ────────────────────────────────────────────────────
print("\n" + "=" * 62, flush=True)
print("  KPI SUMMARY", flush=True)
print("=" * 62, flush=True)

try:
    df_final = pd.read_parquet(DATA_PROCESSED / "anomalies.parquet")
    print(f"  Total Records:       {len(df_final):>10,}", flush=True)
    print(f"  Avg Usage (kWh):     {df_final['Usage_kWh'].mean():>10.2f}", flush=True)
    print(f"  Peak Usage (kWh):    {df_final['Usage_kWh'].max():>10.2f}", flush=True)
    print(f"  Clusters (k):        {df_final['cluster_label'].nunique():>10}", flush=True)
    print(f"  Anomalies Detected:  {df_final['is_anomaly'].sum():>10,}", flush=True)
except Exception as e:
    print(f"  (Could not load final df: {e})", flush=True)

print(f"  RF Test RMSE:        {rf_test_metrics['RMSE']:>10.4f}", flush=True)
print(f"  RF Test R2:          {rf_test_metrics['R2']:>10.4f}", flush=True)
print("=" * 62, flush=True)
print("\nPipeline complete! Run 'streamlit run app.py' to launch the dashboard.", flush=True)
