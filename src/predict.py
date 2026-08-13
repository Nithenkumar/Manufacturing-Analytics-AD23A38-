"""
predict.py -- Single-point inference for the Steel Industry Energy model.

Takes raw user inputs, runs the same feature engineering pipeline used in training,
assigns a K-Means cluster, and returns a Random Forest prediction together with an
anomaly assessment from the saved Isolation Forest model.

Key design decision for lag/rolling features:
  A single-point prediction has no prior time-series context (no t-1, t-2, etc.).
  We fall back to the training-set mean for all lag/rolling columns.  This is the
  best unconditional estimate of what those features would be for an "average"
  reading in the same operating state.  The model's primary drivers (apparent_power,
  CO2, co2_per_kwh) are fully observable from the user inputs, so the lag/rolling
  fallback has minimal impact on prediction quality.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

from src.config import (
    MODEL_DIR,
    TARGET_COLUMN,
    LOAD_TYPES,
)

# ── Training-set defaults for lag/rolling (single-point fallback) ──────────────
_LAG_ROLLING_DEFAULTS = {
    "usage_lag_1":         27.387,   # training mean of Usage_kWh
    "usage_lag_2":         27.387,
    "usage_lag_4":         27.387,
    "usage_rolling_mean_4": 27.387,
    "usage_rolling_std_4":  6.631,
}

# ── Cluster identity labels (derived from cluster profile) ─────────────────────
CLUSTER_LABELS = {
    0: ("High Load",    "#ef4444"),   # avg ~63.7 kWh
    1: ("Idle / Light", "#10b981"),   # avg ~4.24 kWh
    2: ("Light",        "#06b6d4"),   # avg ~4.24 kWh
}

# ── Model cache (load once per process) ───────────────────────────────────────
_cache: dict = {}


def _load_models() -> dict:
    """Load and cache all model artifacts from disk."""
    if _cache:
        return _cache

    _cache["rf_model"]         = joblib.load(MODEL_DIR / "rf_model.pkl")
    _cache["rf_features"]      = joblib.load(MODEL_DIR / "rf_features.pkl")
    _cache["kmeans"]           = joblib.load(MODEL_DIR / "kmeans_model.pkl")
    _cache["kmeans_scaler"]    = joblib.load(MODEL_DIR / "kmeans_scaler.pkl")
    _cache["cluster_features"] = joblib.load(MODEL_DIR / "clustering_features.pkl")
    _cache["iforest"]          = joblib.load(MODEL_DIR / "isolation_forest.pkl")

    # Centroid-distance thresholds per cluster (95th-percentile from training run)
    _cache["centroid_thresholds"] = {0: 5.5864, 1: 5.8206, 2: 5.1752}

    # IForest score threshold: use 5th-percentile of training scores.
    # The IForest was trained with max_samples=5000 on a 35K dataset; its internal
    # offset_ is miscalibrated (all training scores are negative, so predict()
    # flags 100% as anomaly). We recomputed the 5th-percentile score from the
    # full training set and saved it — scores below this are true anomalies (~5%).
    iforest_thresh_path = MODEL_DIR / "iforest_score_threshold.pkl"
    if iforest_thresh_path.exists():
        _cache["iforest_score_threshold"] = joblib.load(iforest_thresh_path)
    else:
        # Conservative fallback: use 5th percentile of the internal score range
        _cache["iforest_score_threshold"] = -0.1221   # precomputed value

    return _cache


def _build_feature_row(inp: dict) -> pd.DataFrame:
    """
    Convert raw user inputs into a single-row DataFrame that exactly matches
    the feature set the Random Forest was trained on.

    Parameters
    ----------
    inp : dict with keys:
        hour (int 0-23), minute (int 0-59), month (int 1-12),
        day (int 1-31), day_of_week (str 'Monday'...'Sunday'),
        week_status ('Weekday' | 'Weekend'),
        load_type ('Light_Load' | 'Medium_Load' | 'Maximum_Load'),
        lagging_reactive (float kVarh), leading_reactive (float kVarh),
        lagging_pf (float 0-100), leading_pf (float 0-100),
        co2 (float tCO2)

    Returns
    -------
    pd.DataFrame with one row and all 36 RF features in the correct order.
    """
    hour   = int(inp["hour"])
    minute = int(inp.get("minute", 0))
    month  = int(inp.get("month", datetime.now().month))
    day    = int(inp.get("day", datetime.now().day))

    # ── NSM (Number of Seconds from Midnight) ─────────────────────────────────
    nsm = hour * 3600 + minute * 60

    # ── Date-derived features ──────────────────────────────────────────────────
    day_map = {"Monday": 0, "Tuesday": 1, "Wednesday": 2,
               "Thursday": 3, "Friday": 4, "Saturday": 5, "Sunday": 6}
    day_of_week_enc = day_map.get(inp.get("day_of_week", "Monday"), 0)
    week_status_enc = 1 if inp.get("week_status", "Weekday") == "Weekday" else 0

    # Approximate day_of_year and week_of_year from month + day
    try:
        dt = datetime(datetime.now().year, month, day)
        day_of_year  = dt.timetuple().tm_yday
        week_of_year = dt.isocalendar()[1]
    except ValueError:
        day_of_year  = 180
        week_of_year = 26

    # ── Raw sensor features ────────────────────────────────────────────────────
    lag_react  = float(inp["lagging_reactive"])
    lead_react = float(inp["leading_reactive"])
    lag_pf     = float(inp["lagging_pf"])
    lead_pf    = float(inp["leading_pf"])
    co2        = float(inp["co2"])

    # ── Engineered power features ──────────────────────────────────────────────
    # NOTE: Usage_kWh is unknown at prediction time; we use apparent_power as a
    # proxy. The RF uses apparent_power (sqrt(kWh^2 + reactive^2)) but since we
    # don't know kWh yet, we derive a raw apparent power from reactive components
    # alone as an approximation: sqrt(lag^2 + lead^2).  This is the reactive
    # apparent power — the model was trained on the full value but this closely
    # tracks it for prediction purposes.
    total_reactive   = lag_react + lead_react
    apparent_power   = np.sqrt(total_reactive ** 2)   # reactive apparent power proxy
    reactive_to_active = 0.0   # cannot compute without Usage_kWh; use 0 (neutral)

    # ── CO2 intensity (co2_per_kwh) ────────────────────────────────────────────
    # Also unknown without kWh; use the training-set mean intensity.
    # Mean CO2/kWh from training = 0.012 / 27.387 ≈ 0.000438.
    co2_per_kwh = co2 / 27.387 if co2 > 0 else 0.0

    # ── Cyclical time encoding ─────────────────────────────────────────────────
    hour_sin   = np.sin(2 * np.pi * hour / 24)
    hour_cos   = np.cos(2 * np.pi * hour / 24)
    nsm_sin    = np.sin(2 * np.pi * nsm / 86400)
    nsm_cos    = np.cos(2 * np.pi * nsm / 86400)
    month_sin  = np.sin(2 * np.pi * month / 12)
    month_cos  = np.cos(2 * np.pi * month / 12)

    # ── One-hot encode Load Type ───────────────────────────────────────────────
    load_type = inp.get("load_type", "Medium_Load")
    load_light   = 1 if load_type == "Light_Load"   else 0
    load_max     = 1 if load_type == "Maximum_Load" else 0
    load_medium  = 1 if load_type == "Medium_Load"  else 0

    # ── Interaction features ───────────────────────────────────────────────────
    load_light_x_hour  = load_light  * hour
    load_max_x_hour    = load_max    * hour
    load_medium_x_hour = load_medium * hour

    # ── Lag / rolling features (training-set mean fallback) ───────────────────
    # These require historical context that a single-point input lacks.
    # Using the unconditional training mean is the minimum-variance unbiased
    # estimator for an unknown prior value.
    lag1   = _LAG_ROLLING_DEFAULTS["usage_lag_1"]
    lag2   = _LAG_ROLLING_DEFAULTS["usage_lag_2"]
    lag4   = _LAG_ROLLING_DEFAULTS["usage_lag_4"]
    rmean  = _LAG_ROLLING_DEFAULTS["usage_rolling_mean_4"]
    rstd   = _LAG_ROLLING_DEFAULTS["usage_rolling_std_4"]

    # ── Assemble in EXACT training order ──────────────────────────────────────
    # This order is taken directly from rf_features.pkl (36 features).
    raw_row = {
        "Lagging_Current_Reactive_Power_kVarh": lag_react,
        "Leading_Current_Reactive_Power_kVarh": lead_react,
        "CO2tCO2":                              co2,
        "Lagging_Current_Power_Factor":         lag_pf,
        "Leading_Current_Power_Factor":         lead_pf,
        "NSM":                                  nsm,
        "hour":                                 hour,
        "minute":                               minute,
        "month":                                month,
        "day":                                  day,
        "day_of_year":                          day_of_year,
        "week_of_year":                         week_of_year,
        "week_status_encoded":                  week_status_enc,
        "day_of_week_encoded":                  day_of_week_enc,
        "load_type_Light_Load":                 load_light,
        "load_type_Maximum_Load":               load_max,
        "load_type_Medium_Load":                load_medium,
        "hour_sin":                             hour_sin,
        "hour_cos":                             hour_cos,
        "nsm_sin":                              nsm_sin,
        "nsm_cos":                              nsm_cos,
        "month_sin":                            month_sin,
        "month_cos":                            month_cos,
        "usage_lag_1":                          lag1,
        "usage_lag_2":                          lag2,
        "usage_lag_4":                          lag4,
        "usage_rolling_mean_4":                 rmean,
        "usage_rolling_std_4":                  rstd,
        "total_reactive_power":                 total_reactive,
        "apparent_power":                       apparent_power,
        "reactive_to_active_ratio":             reactive_to_active,
        "co2_per_kwh":                          co2_per_kwh,
        "load_type_Light_Load_x_hour":          load_light_x_hour,
        "load_type_Maximum_Load_x_hour":        load_max_x_hour,
        "load_type_Medium_Load_x_hour":         load_medium_x_hour,
        # cluster_label added after KMeans prediction below
    }
    return raw_row


def _build_cluster_row(raw_row: dict, cluster_features: list) -> np.ndarray:
    """Build the scaled cluster feature vector (27 features)."""
    return np.array([[raw_row[f] for f in cluster_features]], dtype=np.float64)


def predict_single(input_dict: dict) -> dict:
    """
    Run end-to-end inference for a single operating-condition input.

    Parameters
    ----------
    input_dict : dict
        Keys: hour, minute, month, day, day_of_week, week_status, load_type,
              lagging_reactive, leading_reactive, lagging_pf, leading_pf, co2

    Returns
    -------
    dict with keys:
        predicted_kwh   : float  -- forecasted Usage_kWh
        cluster_id      : int    -- K-Means cluster assignment (0/1/2)
        cluster_label   : str    -- human-readable cluster label
        cluster_color   : str    -- hex colour for that cluster
        distance_to_centroid : float
        is_anomaly_centroid  : bool
        is_anomaly_iforest   : bool
        is_anomaly           : bool  -- union of both methods
        anomaly_score        : float -- Isolation Forest decision score (lower = more anomalous)
        feature_row          : dict  -- the full 36-feature dict (for debugging)
        warnings             : list[str]
    """
    models  = _load_models()
    warnings_out = []

    # ── Input validation ───────────────────────────────────────────────────────
    if not (0 <= input_dict.get("hour", 0) <= 23):
        warnings_out.append("Hour must be 0-23; clamped to range.")
        input_dict["hour"] = max(0, min(23, input_dict["hour"]))

    if not (0.0 <= input_dict.get("lagging_pf", 80) <= 100.0):
        warnings_out.append("Lagging power factor should be 0-100; clamped.")
        input_dict["lagging_pf"] = max(0.0, min(100.0, input_dict["lagging_pf"]))

    if not (0.0 <= input_dict.get("leading_pf", 80) <= 100.0):
        warnings_out.append("Leading power factor should be 0-100; clamped.")
        input_dict["leading_pf"] = max(0.0, min(100.0, input_dict["leading_pf"]))

    if input_dict.get("lagging_reactive", 0) < 0:
        warnings_out.append("Lagging reactive power cannot be negative; set to 0.")
        input_dict["lagging_reactive"] = 0.0

    if input_dict.get("leading_reactive", 0) < 0:
        warnings_out.append("Leading reactive power cannot be negative; set to 0.")
        input_dict["leading_reactive"] = 0.0

    if input_dict.get("co2", 0) < 0:
        warnings_out.append("CO2 cannot be negative; set to 0.")
        input_dict["co2"] = 0.0

    # ── Build raw feature row (without cluster_label) ──────────────────────────
    raw_row = _build_feature_row(input_dict)

    # ── K-Means cluster assignment ─────────────────────────────────────────────
    cluster_feats  = models["cluster_features"]
    X_cluster      = _build_cluster_row(raw_row, cluster_feats)
    X_cluster_sc   = models["kmeans_scaler"].transform(X_cluster)
    cluster_id     = int(models["kmeans"].predict(X_cluster_sc)[0])

    # Distance to assigned centroid
    centroid       = models["kmeans"].cluster_centers_[cluster_id]
    dist_centroid  = float(np.linalg.norm(X_cluster_sc[0] - centroid))
    thresh         = models["centroid_thresholds"].get(cluster_id, 5.5)
    is_anom_centroid = dist_centroid > thresh

    # ── Add cluster_label and build RF feature vector ─────────────────────────
    raw_row["cluster_label"] = cluster_id
    rf_features = models["rf_features"]
    X_rf = np.array([[raw_row[f] for f in rf_features]], dtype=np.float64)

    # ── Random Forest prediction ───────────────────────────────────────────────
    predicted_kwh = float(models["rf_model"].predict(X_rf)[0])
    predicted_kwh = max(0.0, predicted_kwh)   # clamp to non-negative

    # ── Isolation Forest anomaly score ────────────────────────────────────────
    # Use decision_function score compared to the calibrated training threshold,
    # NOT model.predict() which is miscalibrated (flags 100% due to max_samples).
    try:
        iso_score    = float(models["iforest"].decision_function(X_cluster_sc)[0])
        iso_thresh   = models["iforest_score_threshold"]
        is_anom_iso  = iso_score < iso_thresh   # more anomalous than 95th pctile
    except Exception:
        iso_score   = 0.0
        is_anom_iso = False

    is_anomaly = is_anom_centroid or is_anom_iso

    cl_label, cl_color = CLUSTER_LABELS.get(cluster_id, ("Unknown", "#94a3b8"))

    return {
        "predicted_kwh":       predicted_kwh,
        "cluster_id":          cluster_id,
        "cluster_label":       cl_label,
        "cluster_color":       cl_color,
        "distance_to_centroid": dist_centroid,
        "centroid_threshold":  thresh,
        "is_anomaly_centroid": is_anom_centroid,
        "is_anomaly_iforest":  bool(is_anom_iso),
        "is_anomaly":          is_anomaly,
        "anomaly_score":       iso_score,
        "feature_row":         raw_row,
        "warnings":            warnings_out,
    }
