"""
Anomaly Detection -- Flags abnormal consumption intervals using
centroid distance thresholds and Isolation Forest.
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

from src.config import (
    ANOMALY_PERCENTILE,
    ISOLATION_FOREST_CONTAMINATION,
    RANDOM_STATE,
    TARGET_COLUMN,
    MODEL_DIR,
    PLOTS_DIR,
)


def detect_by_centroid_distance(df: pd.DataFrame) -> pd.DataFrame:
    """Flag anomalies based on distance-to-centroid threshold (per cluster)."""
    thresholds = {}
    anomaly_flags = np.zeros(len(df), dtype=bool)

    for cluster in df["cluster_label"].unique():
        mask = (df["cluster_label"] == cluster).values
        distances = df.loc[mask, "distance_to_centroid"].values
        threshold = np.percentile(distances, ANOMALY_PERCENTILE)
        thresholds[cluster] = threshold
        anomaly_flags[mask & (df["distance_to_centroid"].values > threshold)] = True

    df["anomaly_centroid"] = anomaly_flags
    n_anomalies = int(anomaly_flags.sum())
    print(f"  Centroid-distance anomalies: {n_anomalies} ({n_anomalies/len(df)*100:.1f}%)")
    return df


def detect_by_isolation_forest(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Flag anomalies using Isolation Forest on the feature space."""
    try:
        iso = IsolationForest(
            contamination=ISOLATION_FOREST_CONTAMINATION,
            random_state=RANDOM_STATE,
            max_samples=min(10000, len(df)),
            n_jobs=1,
        )
        X = np.ascontiguousarray(df[feature_cols].values, dtype=np.float64)
        preds = iso.fit_predict(X)
        df["anomaly_iforest"] = (preds == -1)
        df["anomaly_score_iforest"] = iso.decision_function(X)

        n_anomalies = int((preds == -1).sum())
        print(f"  Isolation Forest anomalies: {n_anomalies} ({n_anomalies/len(df)*100:.1f}%)")

        joblib.dump(iso, MODEL_DIR / "isolation_forest.pkl")
    except Exception as e:
        print(f"  [WARN] Isolation Forest failed: {e}")
        df["anomaly_iforest"] = False
        df["anomaly_score_iforest"] = 0.0

    return df


def combine_anomaly_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Combine both methods -- flag as anomaly if EITHER method detects it."""
    df["is_anomaly"] = df["anomaly_centroid"] | df["anomaly_iforest"]
    n_combined = int(df["is_anomaly"].sum())
    print(f"  Combined anomalies (union): {n_combined} ({n_combined/len(df)*100:.1f}%)")
    return df


def anomaly_summary(df: pd.DataFrame) -> dict:
    """Summarize anomalies by cluster, hour, and load type."""
    anomaly_mask = df["is_anomaly"]
    anomalies = df[anomaly_mask]

    summary = {
        "total_anomalies": int(anomaly_mask.sum()),
        "anomaly_rate_pct": float(anomaly_mask.sum()) / len(df) * 100,
        "by_cluster": {int(k): int(v) for k, v in anomalies["cluster_label"].value_counts().items()},
        "by_hour": {int(k): int(v) for k, v in anomalies["hour"].value_counts().sort_index().items()} if "hour" in anomalies.columns else {},
    }

    load_cols = [c for c in df.columns if c.startswith("load_type_")]
    if load_cols:
        for lc in load_cols:
            summary[f"anomalies_{lc}"] = int(anomalies[lc].sum())

    print(f"\n[REPORT] Anomaly Summary:")
    print(f"  Total: {summary['total_anomalies']} ({summary['anomaly_rate_pct']:.1f}%)")
    print(f"  By cluster: {summary['by_cluster']}")

    return summary


def plot_anomaly_timeline(df: pd.DataFrame) -> str:
    """Plot anomalies on a usage timeline (downsampled for performance)."""
    try:
        fig, ax = plt.subplots(figsize=(16, 5))
        fig.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#1e293b")

        anomaly_mask = df["is_anomaly"].values
        normal_idx = np.where(~anomaly_mask)[0]
        anomaly_idx = np.where(anomaly_mask)[0]

        # Downsample normal points
        if len(normal_idx) > 5000:
            rng = np.random.RandomState(42)
            normal_idx = rng.choice(normal_idx, size=5000, replace=False)

        usage = df[TARGET_COLUMN].values
        ax.scatter(normal_idx, usage[normal_idx], s=1, alpha=0.3, color="#6366f1", label="Normal")
        ax.scatter(anomaly_idx, usage[anomaly_idx], s=8, alpha=0.8, color="#ef4444", label="Anomaly", zorder=5)

        ax.set_xlabel("Record Index", color="#e2e8f0")
        ax.set_ylabel("Usage (kWh)", color="#e2e8f0")
        ax.set_title("Anomaly Detection Timeline", color="#e2e8f0")
        ax.tick_params(colors="#e2e8f0")
        for spine in ax.spines.values():
            spine.set_color("#334155")
        ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

        plt.tight_layout()
        path = str(PLOTS_DIR / "anomaly_timeline.png")
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"[CHART] Saved anomaly timeline -> {path}")
        return path
    except Exception as e:
        print(f"[WARN] Could not generate anomaly timeline plot: {e}")
        try:
            plt.close("all")
        except Exception:
            pass
        return ""


def run_anomaly_detection(df: pd.DataFrame, feature_cols: list, save: bool = True) -> pd.DataFrame:
    """Execute the full anomaly detection pipeline."""
    print("\n" + "="*60)
    print("[ANOMALY] ANOMALY DETECTION PIPELINE")
    print("="*60)

    df = detect_by_centroid_distance(df)
    df = detect_by_isolation_forest(df, feature_cols)
    df = combine_anomaly_flags(df)
    summary = anomaly_summary(df)
    plot_anomaly_timeline(df)

    if save:
        joblib.dump(summary, MODEL_DIR / "anomaly_summary.pkl")

    return df
