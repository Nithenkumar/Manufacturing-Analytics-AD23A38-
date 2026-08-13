"""
Random Forest Regression -- Forecasts future energy consumption (Usage_kWh).
"""

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
)

from src.config import (
    TARGET_COLUMN,
    RF_N_ESTIMATORS,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_SPLIT,
    RF_RANDOM_STATE,
    TEST_SIZE,
    MODEL_DIR,
    PLOTS_DIR,
)


def get_regression_features(df: pd.DataFrame) -> list:
    """Select features for regression -- all numeric except target and metadata."""
    exclude = [
        TARGET_COLUMN, "date", "Day_of_week", "WeekStatus", "Load_Type",
        "is_outlier", "distance_to_centroid",
    ]
    feature_cols = []
    for col in df.columns:
        if df[col].dtype in ["float64", "float32", "int64", "int32", "uint8", "bool"]:
            if col not in exclude:
                feature_cols.append(col)
    return feature_cols


def split_data(df: pd.DataFrame, feature_cols: list):
    """Chronological 80/20 split (no shuffle for time-series integrity)."""
    split_idx = int(len(df) * (1 - TEST_SIZE))

    X_train = df.iloc[:split_idx][feature_cols].values
    X_test = df.iloc[split_idx:][feature_cols].values
    y_train = df.iloc[:split_idx][TARGET_COLUMN].values
    y_test = df.iloc[split_idx:][TARGET_COLUMN].values

    print(f"  Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
    return X_train, X_test, y_train, y_test, split_idx


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression metrics."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    mape = mean_absolute_percentage_error(y_true, y_pred) * 100
    r2 = r2_score(y_true, y_pred)

    metrics = {"RMSE": rmse, "MAE": mae, "MAPE": mape, "R2": r2}

    print(f"\n{'-'*40}")
    print(f"  RMSE:  {rmse:.4f} kWh")
    print(f"  MAE:   {mae:.4f} kWh")
    print(f"  MAPE:  {mape:.2f}%")
    print(f"  R2:    {r2:.4f}")
    print(f"{'-'*40}")

    return metrics


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray) -> str:
    """Scatter plot: Actual vs Predicted."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.patch.set_facecolor("#0f172a")

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Scatter
    axes[0].scatter(y_true, y_pred, alpha=0.3, s=5, color="#6366f1")
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "--", color="#f59e0b", linewidth=2)
    axes[0].set_xlabel("Actual Usage (kWh)", color="#e2e8f0")
    axes[0].set_ylabel("Predicted Usage (kWh)", color="#e2e8f0")
    axes[0].set_title("Actual vs Predicted", color="#e2e8f0")

    # Residual distribution
    residuals = y_true - y_pred
    axes[1].hist(residuals, bins=50, color="#10b981", alpha=0.7, edgecolor="#0f172a")
    axes[1].axvline(x=0, color="#f59e0b", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Residual (kWh)", color="#e2e8f0")
    axes[1].set_ylabel("Frequency", color="#e2e8f0")
    axes[1].set_title("Residual Distribution", color="#e2e8f0")

    plt.tight_layout()
    path = str(PLOTS_DIR / "actual_vs_predicted.png")
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[CHART] Saved Actual vs Predicted plot -> {path}")
    return path


def train_random_forest(df: pd.DataFrame, save: bool = True) -> dict:
    """Train a Random Forest regressor and evaluate on the test set."""
    print("\n" + "="*60)
    print("[RF] RANDOM FOREST REGRESSION PIPELINE")
    print("="*60)

    feature_cols = get_regression_features(df)
    print(f"  Using {len(feature_cols)} features for regression")

    X_train, X_test, y_train, y_test, split_idx = split_data(df, feature_cols)

    # Train
    print("\n[TRAIN]  Training Random Forest...")
    model = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS,
        max_depth=RF_MAX_DEPTH,
        min_samples_split=RF_MIN_SAMPLES_SPLIT,
        random_state=RF_RANDOM_STATE,
        n_jobs=1,
        verbose=0,
    )
    model.fit(X_train, y_train)

    # Predict
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # Evaluate
    print("\n[METRICS] Train Metrics:")
    train_metrics = evaluate_model(y_train, y_pred_train)
    print("\n[METRICS] Test Metrics:")
    test_metrics = evaluate_model(y_test, y_pred_test)

    # Plots
    plot_actual_vs_predicted(y_test, y_pred_test)

    # Store predictions in a result dict
    result = {
        "model": model,
        "feature_cols": feature_cols,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "y_test": y_test,
        "y_pred_test": y_pred_test,
        "y_train": y_train,
        "y_pred_train": y_pred_train,
        "split_idx": split_idx,
    }

    if save:
        joblib.dump(model, MODEL_DIR / "rf_model.pkl")
        joblib.dump(feature_cols, MODEL_DIR / "rf_features.pkl")
        joblib.dump(test_metrics, MODEL_DIR / "rf_test_metrics.pkl")
        # Save predictions for dashboard
        pred_df = pd.DataFrame({
            "actual": y_test,
            "predicted": y_pred_test,
            "residual": y_test - y_pred_test,
        })
        pred_df.to_parquet(MODEL_DIR / "predictions.parquet", index=False)
        print(f"[SAVE] Saved RF model and predictions -> {MODEL_DIR}")

    return result
