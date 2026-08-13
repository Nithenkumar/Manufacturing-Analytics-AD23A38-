"""
K-Means Clustering -- Groups operating conditions into distinct patterns.
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.decomposition import PCA

from src.config import (
    K_RANGE,
    RANDOM_STATE,
    MODEL_DIR,
    PLOTS_DIR,
    TARGET_COLUMN,
    CLUSTER_COLORS,
)


def get_clustering_features(df: pd.DataFrame) -> list:
    """Select features for clustering (exclude target, metadata, identifiers)."""
    exclude_patterns = [
        TARGET_COLUMN, "date", "Day_of_week", "WeekStatus", "Load_Type",
        "is_outlier", "usage_lag", "usage_rolling",
    ]
    feature_cols = []
    for col in df.columns:
        if df[col].dtype in ["float64", "float32", "int64", "int32"]:
            if not any(pattern in col for pattern in exclude_patterns):
                feature_cols.append(col)
    return feature_cols


def run_elbow_analysis(X_scaled: np.ndarray) -> dict:
    """Run K-Means for multiple k values, compute inertia and silhouette scores."""
    results = {"k": [], "inertia": [], "silhouette": []}

    for k in K_RANGE:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        results["k"].append(k)
        results["inertia"].append(km.inertia_)
        sil = silhouette_score(X_scaled, labels)
        results["silhouette"].append(sil)
        print(f"  k={k}: Inertia={km.inertia_:,.0f}, Silhouette={sil:.4f}")

    return results


def select_optimal_k(results: dict) -> int:
    """Select optimal k based on silhouette score."""
    best_idx = np.argmax(results["silhouette"])
    optimal_k = results["k"][best_idx]
    print(f"\n[TARGET] Optimal k = {optimal_k} (Silhouette = {results['silhouette'][best_idx]:.4f})")
    return optimal_k


def plot_elbow_and_silhouette(results: dict, optimal_k: int) -> str:
    """Generate and save Elbow + Silhouette plots."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0f172a")

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#e2e8f0")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Elbow plot
    axes[0].plot(results["k"], results["inertia"], "o-", color="#6366f1", linewidth=2, markersize=8)
    axes[0].axvline(x=optimal_k, color="#f59e0b", linestyle="--", linewidth=1.5, label=f"Optimal k={optimal_k}")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].set_title("Elbow Method")
    axes[0].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    # Silhouette plot
    axes[1].plot(results["k"], results["silhouette"], "o-", color="#10b981", linewidth=2, markersize=8)
    axes[1].axvline(x=optimal_k, color="#f59e0b", linestyle="--", linewidth=1.5, label=f"Optimal k={optimal_k}")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Analysis")
    axes[1].legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.tight_layout()
    path = str(PLOTS_DIR / "elbow_silhouette.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[CHART] Saved Elbow + Silhouette plot -> {path}")
    return path


def plot_clusters_pca(X_scaled: np.ndarray, labels: np.ndarray, k: int) -> str:
    """2D PCA projection of clusters."""
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    fig, ax = plt.subplots(figsize=(10, 7))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    for i in range(k):
        mask = labels == i
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=CLUSTER_COLORS[i % len(CLUSTER_COLORS)],
            label=f"Cluster {i}", alpha=0.5, s=10,
        )

    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", color="#e2e8f0")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", color="#e2e8f0")
    ax.set_title("K-Means Clusters (PCA Projection)", color="#e2e8f0")
    ax.tick_params(colors="#e2e8f0")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.legend(facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0")

    plt.tight_layout()
    path = str(PLOTS_DIR / "clusters_pca.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[CHART] Saved PCA cluster plot -> {path}")
    return path


def cluster_profile(df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
    """Generate cluster profile -- mean feature values per cluster."""
    profile = df.groupby("cluster_label")[feature_cols + [TARGET_COLUMN]].mean()
    profile["count"] = df.groupby("cluster_label").size()
    profile["pct"] = (profile["count"] / len(df) * 100).round(1)
    return profile


def run_clustering(df: pd.DataFrame, save: bool = True) -> pd.DataFrame:
    """Execute the full K-Means clustering pipeline."""
    print("\n" + "="*60)
    print("[CLUSTER] K-MEANS CLUSTERING PIPELINE")
    print("="*60)

    # Select features
    feature_cols = get_clustering_features(df)
    print(f"  Using {len(feature_cols)} features for clustering")

    X = df[feature_cols].values

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Elbow analysis
    print("\n[METRICS] Running Elbow + Silhouette analysis...")
    results = run_elbow_analysis(X_scaled)
    optimal_k = select_optimal_k(results)

    # Final K-Means
    kmeans = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    df = df.copy()
    df["cluster_label"] = labels

    # Compute distance to centroid for each point
    distances = np.linalg.norm(
        X_scaled - kmeans.cluster_centers_[labels], axis=1
    )
    df["distance_to_centroid"] = distances

    # Generate plots
    plot_elbow_and_silhouette(results, optimal_k)
    plot_clusters_pca(X_scaled, labels, optimal_k)

    # Cluster profile
    profile = cluster_profile(df, feature_cols)
    print("\n[REPORT] Cluster Profiles:")
    print(profile[[TARGET_COLUMN, "count", "pct"]].to_string())

    # Save models
    if save:
        joblib.dump(kmeans, MODEL_DIR / "kmeans_model.pkl")
        joblib.dump(scaler, MODEL_DIR / "kmeans_scaler.pkl")
        joblib.dump(feature_cols, MODEL_DIR / "clustering_features.pkl")
        joblib.dump(results, MODEL_DIR / "elbow_results.pkl")
        profile.to_csv(MODEL_DIR / "cluster_profile.csv")
        print(f"[SAVE] Saved K-Means model, scaler, and profile -> {MODEL_DIR}")

    return df
