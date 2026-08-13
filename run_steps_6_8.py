"""
Steps 6-8: Anomaly Detection, Feature Importance, Segmented Reports
Fully inlined approach - proven to work on Python 3.13 Windows.
"""
import os, sys, gc
os.environ['LOKY_MAX_CPU_COUNT'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from pathlib import Path

DATA_PROCESSED = Path(r"d:\manufact\data\processed")
MODEL_DIR = Path(r"d:\manufact\models")
PLOTS_DIR = Path(r"d:\manufact\outputs\plots")
REPORTS_DIR = Path(r"d:\manufact\outputs\reports")
TARGET_COLUMN = "Usage_kWh"

# ── STEP 6: Anomaly Detection ──────────────────────────────────────
print("STEP 6: Anomaly detection...", flush=True)
df = pd.read_parquet(DATA_PROCESSED / "clustered.parquet")
print(f"  Loaded {len(df)} rows, {len(df.columns)} cols", flush=True)

dist_vals = df["distance_to_centroid"].values
cluster_vals = df["cluster_label"].values

# Method 1: Centroid distance
anomaly_centroid = np.zeros(len(df), dtype=bool)
for cluster_id in np.unique(cluster_vals):
    idx = np.where(cluster_vals == cluster_id)[0]
    d = dist_vals[idx]
    thresh = np.percentile(d, 95)
    above = idx[d > thresh]
    anomaly_centroid[above] = True
print(f"  Centroid anomalies: {anomaly_centroid.sum()}", flush=True)
df["anomaly_centroid"] = anomaly_centroid

# Method 2: Isolation Forest
feat_cols = [c for c in df.columns
             if df[c].dtype.kind in ("f", "i", "u")
             and c not in {TARGET_COLUMN, "distance_to_centroid", "cluster_label", "anomaly_centroid"}
             and "usage_lag" not in c and "usage_rolling" not in c
             and "date" not in c and "Day_of_week" not in c
             and "WeekStatus" not in c and "Load_Type" not in c
             and "is_outlier" not in c]

try:
    X_iso = df[feat_cols].values.astype(np.float64, copy=True)
    iso = IsolationForest(contamination=0.05, random_state=42, max_samples=5000, n_jobs=1)
    preds = iso.fit_predict(X_iso)
    scores = iso.decision_function(X_iso)
    anomaly_iforest = (preds == -1)
    print(f"  IForest anomalies: {anomaly_iforest.sum()}", flush=True)
    joblib.dump(iso, MODEL_DIR / "isolation_forest.pkl")
    del X_iso, iso, preds; gc.collect()
except Exception as e:
    print(f"  [WARN] IForest failed: {e}", flush=True)
    anomaly_iforest = np.zeros(len(df), dtype=bool)
    scores = np.zeros(len(df))

df["anomaly_iforest"] = anomaly_iforest
df["anomaly_score_iforest"] = scores
df["is_anomaly"] = anomaly_centroid | anomaly_iforest
n_total = int(df["is_anomaly"].sum())
print(f"  Combined anomalies: {n_total} ({n_total/len(df)*100:.1f}%)", flush=True)

# Use numpy-level ops for summary to avoid boolean DataFrame indexing crash
anom_mask_np = df["is_anomaly"].values.astype(bool)
cl_vals = df["cluster_label"].values
hour_vals = df["hour"].values if "hour" in df.columns else None

by_cluster_raw = {}
for cl in np.unique(cl_vals):
    by_cluster_raw[int(cl)] = int(np.sum(anom_mask_np & (cl_vals == cl)))

by_hour_raw = {}
if hour_vals is not None:
    for h in range(24):
        cnt = int(np.sum(anom_mask_np & (hour_vals == h)))
        if cnt > 0:
            by_hour_raw[h] = cnt

summary = {
    "total_anomalies": n_total,
    "anomaly_rate_pct": n_total / len(df) * 100,
    "by_cluster": by_cluster_raw,
    "by_hour": by_hour_raw,
}
print(f"  By cluster: {summary['by_cluster']}", flush=True)
import json
with open(MODEL_DIR / "anomaly_summary.json", "w") as jf:
    json.dump(summary, jf)
joblib.dump(summary, MODEL_DIR / "anomaly_summary.pkl")
print("  Summary saved", flush=True)

# Save — drop datetime column to avoid pyarrow issues
save_df = df.drop(columns=["date"], errors="ignore")
save_df.to_parquet(DATA_PROCESSED / "anomalies.parquet", index=False)
print("  [SAVE] anomalies.parquet saved", flush=True)

del df, save_df, anomaly_centroid, anomaly_iforest, scores; gc.collect()

# ── STEP 7: Feature Importance ─────────────────────────────────────
print("\nSTEP 7: Feature importance...", flush=True)
rf_model = joblib.load(MODEL_DIR / "rf_model.pkl")
rf_feature_cols = joblib.load(MODEL_DIR / "rf_features.pkl")

importances = rf_model.feature_importances_
fi_df = pd.DataFrame({"feature": rf_feature_cols, "importance": importances})
fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
fi_df["rank"] = range(1, len(fi_df) + 1)
fi_df["cumulative"] = fi_df["importance"].cumsum()

def assign_category(name):
    n = name.lower()
    if any(k in n for k in ["hour","nsm","month","day","week","minute","sin","cos"]):
        return "Time"
    elif any(k in n for k in ["lag","rolling"]): return "Temporal"
    elif any(k in n for k in ["reactive","active","apparent","power_factor","power"]): return "Power"
    elif any(k in n for k in ["co2","emission"]): return "Emissions"
    elif any(k in n for k in ["load_type","load"]): return "Load Type"
    elif "cluster" in n: return "Cluster"
    return "Other"

fi_df["category"] = fi_df["feature"].apply(assign_category)
fi_df.to_csv(MODEL_DIR / "feature_importances.csv", index=False)

print(f"\n  Top 10 Features:")
for _, row in fi_df.head(10).iterrows():
    bar = "#" * int(row["importance"] * 100)
    print(f"    {row['rank']:2d}. {row['feature']:35s} {row['importance']:.4f}  {bar}")

del rf_model; gc.collect()

# ── STEP 8: Segmented Reports ──────────────────────────────────────
print("\nSTEP 8: Segmented reports...", flush=True)
df_r = pd.read_parquet(DATA_PROCESSED / "anomalies.parquet")

def assign_shift(h):
    if 0 <= h < 6: return "Night Shift"
    elif 6 <= h < 14: return "Morning Shift"
    elif 14 <= h < 22: return "Afternoon Shift"
    else: return "Late Night"

df_r["shift"] = df_r["hour"].apply(assign_shift)

# Reconstruct Load_Type from dummies if needed
load_cols = [c for c in df_r.columns if c.startswith("load_type_")]
if "Load_Type" not in df_r.columns and load_cols:
    df_r["Load_Type"] = "Unknown"
    for lc in load_cols:
        name = lc.replace("load_type_", "").replace("_", " ")
        df_r.loc[df_r[lc] == 1, "Load_Type"] = name

co2_col = next((c for c in df_r.columns if "co2" in c.lower() and "per" not in c.lower()), None)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Shift report
agg = {TARGET_COLUMN: ["mean", "sum", "count"]}
if co2_col: agg[co2_col] = ["mean", "sum"]
s_report = df_r.groupby("shift").agg(agg)
s_report.columns = ["_".join(c) for c in s_report.columns]
s_report[f"{TARGET_COLUMN}_pct"] = (s_report[f"{TARGET_COLUMN}_sum"] / df_r[TARGET_COLUMN].sum() * 100).round(1)
s_report.to_csv(REPORTS_DIR / "shift_report.csv")
print("  [SAVE] shift_report.csv", flush=True)
print("\n  Shift Report:")
print(s_report[[f"{TARGET_COLUMN}_mean", f"{TARGET_COLUMN}_sum", f"{TARGET_COLUMN}_pct"]].round(2).to_string())

# Load type report
if "Load_Type" in df_r.columns:
    l_report = df_r.groupby("Load_Type").agg(agg)
    l_report.columns = ["_".join(c) for c in l_report.columns]
    l_report[f"{TARGET_COLUMN}_pct"] = (l_report[f"{TARGET_COLUMN}_sum"] / df_r[TARGET_COLUMN].sum() * 100).round(1)
    l_report.to_csv(REPORTS_DIR / "load_type_report.csv")
    print("\n  [SAVE] load_type_report.csv")
    print("\n  Load Type Report:")
    print(l_report[[f"{TARGET_COLUMN}_mean", f"{TARGET_COLUMN}_sum", f"{TARGET_COLUMN}_pct"]].round(2).to_string())

# Pivot
if "Load_Type" in df_r.columns:
    pivot = pd.pivot_table(df_r, values=TARGET_COLUMN, index="shift", columns="Load_Type", aggfunc="mean")
    pivot.to_csv(REPORTS_DIR / "shift_load_pivot.csv")
    print("\n  [SAVE] shift_load_pivot.csv")
    print("\n  Shift x Load Pivot (Mean kWh):")
    print(pivot.round(2).to_string())

print("\nSTEPS 6-8 COMPLETE", flush=True)
