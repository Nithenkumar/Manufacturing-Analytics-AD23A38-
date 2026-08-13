# ⚡ Steel Industry Energy Consumption Analysis

AI-based system for analyzing and forecasting industrial energy consumption using **K-Means Clustering** and **Random Forest Regression**, with anomaly detection, feature importance analysis, and segmented operational reports.

## 📋 Dataset

- **Source**: [UCI Steel Industry Energy Consumption Dataset](https://archive.ics.uci.edu/dataset/851/steel+industry+energy+consumption)
- **Records**: ~35,041 (15-minute intervals)
- **Target**: `Usage_kWh`

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full ML pipeline
python main.py

# 3. Launch the interactive dashboard
streamlit run app.py
```

## 🏗️ Project Structure

```
├── data/raw/              # Original CSV dataset
├── data/processed/        # Cleaned + feature-engineered parquet
├── src/
│   ├── config.py          # Central configuration
│   ├── data_loader.py     # Data download & loading
│   ├── preprocessing.py   # Cleaning & encoding
│   ├── feature_engineering.py  # Derived features
│   ├── clustering.py      # K-Means clustering
│   ├── regression.py      # Random Forest regression
│   ├── anomaly_detection.py    # Anomaly detection
│   ├── feature_importance.py   # Feature importance analysis
│   ├── segmented_reports.py    # Shift & load-type reports
│   └── utils.py           # Shared utilities
├── models/                # Saved models & artifacts
├── outputs/plots/         # Generated visualizations
├── outputs/reports/       # Exported CSV reports
├── main.py                # CLI pipeline runner
└── app.py                 # Streamlit dashboard
```

## 📊 Pipeline Steps

1. **Data Ingestion** — Download & profile the UCI dataset
2. **Preprocessing** — Clean, encode, detect outliers (IQR)
3. **Feature Engineering** — Cyclical time, lag/rolling, power ratios, CO₂ intensity
4. **K-Means Clustering** — Elbow + Silhouette analysis for optimal k
5. **Random Forest Regression** — Forecast Usage_kWh with cluster labels as features
6. **Anomaly Detection** — Centroid distance + Isolation Forest
7. **Feature Importance** — Ranked & categorized importance analysis
8. **Segmented Reports** — Shift × Load Type aggregations

## 🖥️ Dashboard Pages

| Page | Content |
|---|---|
| 📊 Overview | KPIs, usage distribution, hourly trends, load breakdown |
| 🔬 Clustering | Elbow/Silhouette plots, PCA scatter, cluster profiles |
| 📈 Forecasting | Actual vs Predicted, residuals, prediction timeline |
| ⚠️ Anomalies | Anomaly counts, by-cluster/hour breakdown, timeline |
| 🏭 Feature Importance | Ranked bar chart, category-level summary |
| 📋 Segmented Reports | Shift/Load reports, pivot heatmap, CSV download |
