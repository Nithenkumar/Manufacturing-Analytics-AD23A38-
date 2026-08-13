import os
os.environ['LOKY_MAX_CPU_COUNT'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import sys
print("Python:", sys.version)
print("Step 1: Loading data...")

from src.data_loader import load_raw_data
df = load_raw_data()
print(f"  Loaded {len(df)} rows")

print("Step 2: Preprocessing...")
from src.preprocessing import preprocess
df = preprocess(df)
print(f"  Cleaned: {len(df)} rows")

print("Step 3: Feature engineering...")
from src.feature_engineering import engineer_features
df = engineer_features(df)
print(f"  Features: {len(df)} rows, {len(df.columns)} cols")

print("Step 4: Clustering...")
from src.clustering import run_clustering
df = run_clustering(df)
print(f"  Clusters assigned")

print("Step 5: Random Forest...")
from src.regression import train_random_forest
rf_result = train_random_forest(df)
print(f"  RF done")

print("Step 6: Anomaly detection...")
from src.anomaly_detection import run_anomaly_detection
from src.clustering import get_clustering_features
clustering_features = get_clustering_features(df)
df = run_anomaly_detection(df, clustering_features)
print(f"  Anomalies detected")

print("Step 7: Feature importance...")
from src.feature_importance import run_feature_importance
fi_df = run_feature_importance(rf_result["model"], rf_result["feature_cols"])
print(f"  Feature importance done")

print("Step 8: Segmented reports...")
from src.segmented_reports import generate_segmented_reports
reports = generate_segmented_reports(df)
print(f"  Reports done")

print("\n=== PIPELINE COMPLETE ===")
test_metrics = rf_result["test_metrics"]
print(f"  RMSE: {test_metrics['RMSE']:.4f}")
print(f"  MAPE: {test_metrics['MAPE']:.2f}%")
print(f"  R2:   {test_metrics['R2']:.4f}")
print(f"  Anomalies: {df['is_anomaly'].sum()}")
