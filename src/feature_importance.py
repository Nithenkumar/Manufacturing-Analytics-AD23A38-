"""
Feature Importance Analysis -- Explains which inputs drive energy predictions.
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

from src.config import MODEL_DIR, PLOTS_DIR, COLORS


def extract_feature_importances(model, feature_cols: list) -> pd.DataFrame:
    """Extract and rank feature importances from a trained Random Forest."""
    importances = model.feature_importances_
    fi_df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    fi_df["cumulative"] = fi_df["importance"].cumsum()
    fi_df["rank"] = range(1, len(fi_df) + 1)

    return fi_df


def categorize_features(fi_df: pd.DataFrame) -> pd.DataFrame:
    """Group features into interpretable categories."""
    def assign_category(name):
        name_lower = name.lower()
        if any(k in name_lower for k in ["hour", "nsm", "month", "day", "week", "minute", "sin", "cos", "cyclical"]):
            return "Time"
        elif any(k in name_lower for k in ["lag", "rolling"]):
            return "Temporal (Lag/Rolling)"
        elif any(k in name_lower for k in ["reactive", "active", "apparent", "power_factor", "power"]):
            return "Power"
        elif any(k in name_lower for k in ["co2", "emission"]):
            return "Emissions"
        elif any(k in name_lower for k in ["load_type", "load"]):
            return "Load Type"
        elif "cluster" in name_lower:
            return "Cluster"
        else:
            return "Other"

    fi_df = fi_df.copy()
    fi_df["category"] = fi_df["feature"].apply(assign_category)
    return fi_df


def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 20) -> str:
    """Horizontal bar chart of top-N feature importances."""
    top = fi_df.head(top_n).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, max(6, top_n * 0.35)))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    # Color by category
    category_colors = {
        "Time": "#6366f1",
        "Temporal (Lag/Rolling)": "#8b5cf6",
        "Power": "#06b6d4",
        "Emissions": "#10b981",
        "Load Type": "#f59e0b",
        "Cluster": "#ec4899",
        "Other": "#94a3b8",
    }

    colors = [category_colors.get(cat, "#94a3b8") for cat in top["category"]]

    ax.barh(range(len(top)), top["importance"], color=colors, edgecolor="#0f172a", height=0.7)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top["feature"], fontsize=9)
    ax.set_xlabel("Importance", color="#e2e8f0")
    ax.set_title(f"Top {top_n} Feature Importances", color="#e2e8f0", fontsize=14)
    ax.tick_params(colors="#e2e8f0")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    # Legend
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in category_colors.values()]
    ax.legend(handles, category_colors.keys(),
              loc="lower right", facecolor="#1e293b", edgecolor="#334155", labelcolor="#e2e8f0",
              fontsize=8)

    plt.tight_layout()
    path = str(PLOTS_DIR / "feature_importance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[CHART] Saved feature importance plot -> {path}")
    return path


def plot_grouped_importance(fi_df: pd.DataFrame) -> str:
    """Bar chart of aggregated importance by category."""
    grouped = fi_df.groupby("category")["importance"].sum().sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    category_colors = {
        "Time": "#6366f1", "Temporal (Lag/Rolling)": "#8b5cf6",
        "Power": "#06b6d4", "Emissions": "#10b981",
        "Load Type": "#f59e0b", "Cluster": "#ec4899", "Other": "#94a3b8",
    }
    colors = [category_colors.get(cat, "#94a3b8") for cat in grouped.index]

    ax.barh(range(len(grouped)), grouped.values, color=colors, edgecolor="#0f172a", height=0.6)
    ax.set_yticks(range(len(grouped)))
    ax.set_yticklabels(grouped.index, fontsize=10)
    ax.set_xlabel("Total Importance", color="#e2e8f0")
    ax.set_title("Feature Importance by Category", color="#e2e8f0", fontsize=14)
    ax.tick_params(colors="#e2e8f0")
    for spine in ax.spines.values():
        spine.set_color("#334155")

    plt.tight_layout()
    path = str(PLOTS_DIR / "grouped_importance.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[CHART] Saved grouped importance plot -> {path}")
    return path


def run_feature_importance(model, feature_cols: list, save: bool = True) -> pd.DataFrame:
    """Execute the full feature importance analysis."""
    print("\n" + "="*60)
    print("[ANALYSIS] FEATURE IMPORTANCE ANALYSIS")
    print("="*60)

    fi_df = extract_feature_importances(model, feature_cols)
    fi_df = categorize_features(fi_df)

    print(f"\n[REPORT] Top 10 Features:")
    for _, row in fi_df.head(10).iterrows():
        bar = "#" * int(row["importance"] * 100)
        print(f"  {row['rank']:2d}. {row['feature']:35s} {row['importance']:.4f}  {bar}")

    plot_feature_importance(fi_df)
    plot_grouped_importance(fi_df)

    if save:
        fi_df.to_csv(MODEL_DIR / "feature_importances.csv", index=False)
        print(f"[SAVE] Saved feature importances -> {MODEL_DIR / 'feature_importances.csv'}")

    return fi_df
