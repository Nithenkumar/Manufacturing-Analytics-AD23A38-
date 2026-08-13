"""
CLI Pipeline Runner -- Orchestrates the full end-to-end ML pipeline.
Usage: python main.py
"""

import sys
import os
import time
import warnings
warnings.filterwarnings("ignore")

from src.data_loader import download_dataset, load_raw_data, profile_data
from src.preprocessing import preprocess
from src.feature_engineering import engineer_features
from src.clustering import run_clustering, get_clustering_features
from src.regression import train_random_forest, get_regression_features
from src.anomaly_detection import run_anomaly_detection
from src.feature_importance import run_feature_importance
from src.segmented_reports import generate_segmented_reports


def print_banner():
    """Display a project banner."""
    print("")
    print("=" * 62)
    print("  Steel Industry Energy Consumption Analysis")
    print("  AI-Based Forecasting & Anomaly Detection")
    print("=" * 62)
    print("")


def main():
    start_time = time.time()
    print_banner()

    # Step 1: Data Ingestion
    print("-" * 60)
    print("STEP 1/8 -- DATA INGESTION")
    print("-" * 60)
    download_dataset()
    df_raw = load_raw_data()
    profile = profile_data(df_raw)

    # Step 2: Preprocessing
    print("-" * 60)
    print("STEP 2/8 -- PREPROCESSING")
    print("-" * 60)
    df_clean = preprocess(df_raw)

    # Step 3: Feature Engineering
    print("-" * 60)
    print("STEP 3/8 -- FEATURE ENGINEERING")
    print("-" * 60)
    df_features = engineer_features(df_clean)

    # Step 4: K-Means Clustering
    print("-" * 60)
    print("STEP 4/8 -- K-MEANS CLUSTERING")
    print("-" * 60)
    df_clustered = run_clustering(df_features)

    # Step 5: Random Forest Regression
    print("-" * 60)
    print("STEP 5/8 -- RANDOM FOREST REGRESSION")
    print("-" * 60)
    rf_result = train_random_forest(df_clustered)

    # Step 6: Anomaly Detection
    print("-" * 60)
    print("STEP 6/8 -- ANOMALY DETECTION")
    print("-" * 60)
    clustering_features = get_clustering_features(df_clustered)
    df_anomalies = run_anomaly_detection(df_clustered, clustering_features)

    # Step 7: Feature Importance
    print("-" * 60)
    print("STEP 7/8 -- FEATURE IMPORTANCE ANALYSIS")
    print("-" * 60)
    fi_df = run_feature_importance(
        rf_result["model"], rf_result["feature_cols"]
    )

    # Step 8: Segmented Reports
    print("-" * 60)
    print("STEP 8/8 -- SEGMENTED REPORTS")
    print("-" * 60)
    reports = generate_segmented_reports(df_anomalies)

    # Final KPI Summary
    elapsed = time.time() - start_time
    test_metrics = rf_result["test_metrics"]

    print("")
    print("=" * 62)
    print("  KPI SUMMARY")
    print("=" * 62)
    print(f"  Total Records:       {len(df_anomalies):>10,}")
    print(f"  Avg Usage (kWh):     {df_anomalies['Usage_kWh'].mean():>10.2f}")
    print(f"  Peak Usage (kWh):    {df_anomalies['Usage_kWh'].max():>10.2f}")
    print(f"  Clusters (k):        {df_anomalies['cluster_label'].nunique():>10}")
    print(f"  Anomalies Detected:  {df_anomalies['is_anomaly'].sum():>10,}")
    print(f"  RF Test RMSE:        {test_metrics['RMSE']:>10.4f}")
    print(f"  RF Test MAPE:        {test_metrics['MAPE']:>10.2f}%")
    print(f"  RF Test R2:          {test_metrics['R2']:>10.4f}")
    print(f"  Pipeline Time:       {elapsed:>10.1f}s")
    print("=" * 62)
    print("")
    print("Pipeline complete! Run 'streamlit run app.py' to launch the dashboard.")
    print("")


if __name__ == "__main__":
    main()
