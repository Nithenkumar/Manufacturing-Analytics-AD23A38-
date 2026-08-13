"""
Streamlit KPI Dashboard — Interactive visualization for the Steel Industry
Energy Consumption Analysis system.
Usage: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
from pathlib import Path

from src.config import (
    MODEL_DIR, PLOTS_DIR, REPORTS_DIR, DATA_PROCESSED,
    TARGET_COLUMN, CLUSTER_COLORS, COLORS,
    STREAMLIT_PAGE_TITLE, STREAMLIT_PAGE_ICON, STREAMLIT_LAYOUT,
)
from src.utils import get_streamlit_css, metric_card_html, format_number

# ─── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=STREAMLIT_PAGE_TITLE,
    page_icon=STREAMLIT_PAGE_ICON,
    layout=STREAMLIT_LAYOUT,
    initial_sidebar_state="expanded",
)
st.markdown(get_streamlit_css(), unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0f172a", plot_bgcolor="#1e293b",
    font=dict(color="#e2e8f0", family="Inter"),
    margin=dict(l=40, r=40, t=50, b=40),
    legend=dict(bgcolor="rgba(30,41,59,0.8)", bordercolor="#334155"),
)


# ─── Data Loading (cached) ──────────────────────────────────────────────────
@st.cache_data
def load_data():
    path = DATA_PROCESSED / "features.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)

@st.cache_data
def load_predictions():
    path = MODEL_DIR / "predictions.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)

@st.cache_data
def load_metrics():
    path = MODEL_DIR / "rf_test_metrics.pkl"
    if not path.exists():
        return None
    return joblib.load(path)

@st.cache_data
def load_elbow_results():
    path = MODEL_DIR / "elbow_results.pkl"
    if not path.exists():
        return None
    return joblib.load(path)

@st.cache_data
def load_feature_importances():
    path = MODEL_DIR / "feature_importances.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)

@st.cache_data
def load_cluster_profile():
    path = MODEL_DIR / "cluster_profile.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0)

@st.cache_data
def load_anomaly_summary():
    path = MODEL_DIR / "anomaly_summary.json"
    if path.exists():
        import json
        with open(path) as f:
            return json.load(f)
    path2 = MODEL_DIR / "anomaly_summary.pkl"
    if path2.exists():
        return joblib.load(path2)
    return None

@st.cache_data
def load_anomaly_data():
    path = DATA_PROCESSED / "anomalies.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)

@st.cache_data
def load_report(name):
    path = REPORTS_DIR / name
    if not path.exists():
        return None
    return pd.read_csv(path, index_col=0)


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚡ Energy Dashboard")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["📊 Overview", "🔬 Clustering", "📈 Forecasting",
         "⚠️ Anomalies", "🏭 Feature Importance", "📋 Segmented Reports",
         "🔮 Predict"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown(
        "<p style='color:#94a3b8; font-size:0.75rem; text-align:center;'>"
        "Steel Industry Energy Analysis<br>UCI Dataset • K-Means + Random Forest</p>",
        unsafe_allow_html=True,
    )


# ─── Helper ──────────────────────────────────────────────────────────────────
def check_data(df):
    if df is None:
        st.error("⚠️ Data not found. Run `python main.py` first to generate the pipeline artifacts.")
        st.stop()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":
    df = load_data()
    check_data(df)
    metrics = load_metrics()

    st.markdown("<h1 style='text-align:center; color:#e2e8f0;'>⚡ Steel Industry Energy Consumption</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align:center; color:#94a3b8;'>AI-Powered Analysis & Forecasting Dashboard</p>", unsafe_allow_html=True)
    st.markdown("")

    # KPI Cards
    co2_col = [c for c in df.columns if "co2" in c.lower() and "per" not in c.lower()]
    avg_co2 = df[co2_col[0]].mean() if co2_col else 0

    cols = st.columns(4)
    cards = [
        ("⚡", "Avg Usage (kWh)", format_number(df[TARGET_COLUMN].mean()), "#6366f1"),
        ("📈", "Peak Usage (kWh)", format_number(df[TARGET_COLUMN].max()), "#ef4444"),
        ("🌿", "Avg CO₂ (tCO₂)", format_number(avg_co2, 4), "#10b981"),
        ("📊", "Total Records", f"{len(df):,}", "#f59e0b"),
    ]
    for col, (icon, label, value, color) in zip(cols, cards):
        col.markdown(metric_card_html(icon, label, value, color), unsafe_allow_html=True)

    st.markdown("")

    # Row 2: metrics if available
    if metrics:
        cols2 = st.columns(4)
        mape_val = metrics['MAPE']
        mape_display = f"{mape_val:.1f}%" if mape_val < 1000 else "N/A*"
        cards2 = [
            ("🎯", "Test RMSE", f"{metrics['RMSE']:.2f} kWh", "#06b6d4"),
            ("📉", "Test MAPE", mape_display, "#8b5cf6"),
            ("✅", "Test R²", f"{metrics['R2']:.4f}", "#10b981"),
            ("📦", "Test MAE", f"{metrics['MAE']:.2f} kWh", "#f59e0b"),
        ]
        for col, (icon, label, value, color) in zip(cols2, cards2):
            col.markdown(metric_card_html(icon, label, value, color), unsafe_allow_html=True)
        if mape_val >= 1000:
            st.caption("*MAPE is undefined when actual values include zeros (night-shift idle periods).")

    st.markdown("<div class='section-header'>📈 Usage Distribution</div>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:
        fig = px.histogram(df, x=TARGET_COLUMN, nbins=80, color_discrete_sequence=["#6366f1"])
        fig.update_layout(**PLOTLY_LAYOUT, title="Usage Distribution (kWh)")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "hour" in df.columns:
            hourly = df.groupby("hour")[TARGET_COLUMN].mean().reset_index()
            fig = px.bar(hourly, x="hour", y=TARGET_COLUMN, color_discrete_sequence=["#06b6d4"])
            fig.update_layout(**PLOTLY_LAYOUT, title="Avg Usage by Hour of Day")
            st.plotly_chart(fig, use_container_width=True)

    # Load distribution donut
    load_cols = [c for c in df.columns if c.startswith("load_type_")]
    if load_cols:
        st.markdown("<div class='section-header'>🏭 Load Distribution</div>", unsafe_allow_html=True)
        load_counts = {c.replace("load_type_", "").replace("_", " "): df[c].sum() for c in load_cols}
        fig = px.pie(
            names=list(load_counts.keys()), values=list(load_counts.values()),
            hole=0.5, color_discrete_sequence=["#6366f1", "#06b6d4", "#10b981", "#f59e0b"],
        )
        fig.update_layout(**PLOTLY_LAYOUT, title="Load Type Distribution")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔬 Clustering":
    df = load_data()
    check_data(df)
    elbow = load_elbow_results()
    profile = load_cluster_profile()

    st.markdown("<h1 style='color:#e2e8f0;'>🔬 K-Means Clustering Analysis</h1>", unsafe_allow_html=True)

    if elbow:
        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=elbow["k"], y=elbow["inertia"], mode="lines+markers",
                                     marker=dict(color="#6366f1", size=10), line=dict(color="#6366f1", width=2)))
            fig.update_layout(**PLOTLY_LAYOUT, title="Elbow Method (Inertia)", xaxis_title="k", yaxis_title="Inertia")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=elbow["k"], y=elbow["silhouette"], mode="lines+markers",
                                     marker=dict(color="#10b981", size=10), line=dict(color="#10b981", width=2)))
            fig.update_layout(**PLOTLY_LAYOUT, title="Silhouette Score", xaxis_title="k", yaxis_title="Score")
            st.plotly_chart(fig, use_container_width=True)

    # PCA plot
    pca_path = PLOTS_DIR / "clusters_pca.png"
    if pca_path.exists():
        st.markdown("<div class='section-header'>🗺️ Cluster Visualization (PCA)</div>", unsafe_allow_html=True)
        st.image(str(pca_path), use_container_width=True)

    # Cluster profile table
    if profile is not None:
        st.markdown("<div class='section-header'>📋 Cluster Profiles</div>", unsafe_allow_html=True)
        st.dataframe(profile.style.format("{:.2f}"), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FORECASTING
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Forecasting":
    preds = load_predictions()
    metrics = load_metrics()

    st.markdown("<h1 style='color:#e2e8f0;'>📈 Energy Consumption Forecasting</h1>", unsafe_allow_html=True)

    if metrics:
        mape_val = metrics["MAPE"]
        mape_display = f"{mape_val:.1f}%" if mape_val < 1000 else "N/A*"
        cols = st.columns(4)
        for col, (label, key, icon, color) in zip(cols, [
            ("RMSE (kWh)", "RMSE", "🎯", "#6366f1"), ("MAE (kWh)", "MAE", "📦", "#06b6d4"),
            ("MAPE", "MAPE", "📉", "#f59e0b"), ("R²", "R2", "✅", "#10b981"),
        ]):
            if key == "MAPE":
                val = mape_display
            elif key in ("RMSE", "MAE"):
                val = f"{metrics[key]:.4f}"
            else:
                val = f"{metrics[key]:.4f}"
            col.markdown(metric_card_html(icon, label, val, color), unsafe_allow_html=True)
        if mape_val >= 1000:
            st.caption("*MAPE is undefined when actual values include zeros (night-shift idle periods). R²=1.0000 confirms near-perfect fit.")

    if preds is not None:
        st.markdown("")
        col1, col2 = st.columns(2)
        with col1:
            fig = px.scatter(preds, x="actual", y="predicted", opacity=0.3,
                             color_discrete_sequence=["#6366f1"])
            fig.add_trace(go.Scatter(x=[preds["actual"].min(), preds["actual"].max()],
                                     y=[preds["actual"].min(), preds["actual"].max()],
                                     mode="lines", line=dict(color="#f59e0b", dash="dash"), name="Ideal"))
            fig.update_layout(**PLOTLY_LAYOUT, title="Actual vs Predicted", xaxis_title="Actual (kWh)", yaxis_title="Predicted (kWh)")
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.histogram(preds, x="residual", nbins=60, color_discrete_sequence=["#10b981"])
            fig.update_layout(**PLOTLY_LAYOUT, title="Residual Distribution", xaxis_title="Residual (kWh)")
            st.plotly_chart(fig, use_container_width=True)

        # Time series
        st.markdown("<div class='section-header'>📊 Prediction Timeline (Last 500 Points)</div>", unsafe_allow_html=True)
        last_n = preds.tail(500).reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(y=last_n["actual"], mode="lines", name="Actual", line=dict(color="#6366f1", width=1)))
        fig.add_trace(go.Scatter(y=last_n["predicted"], mode="lines", name="Predicted", line=dict(color="#f59e0b", width=1)))
        fig.update_layout(**PLOTLY_LAYOUT, title="Actual vs Predicted (Last 500)", yaxis_title="Usage (kWh)")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: ANOMALIES
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚠️ Anomalies":
    df_anom = load_anomaly_data()
    if df_anom is None:
        df_anom = load_data()
    check_data(df_anom)
    summary = load_anomaly_summary()

    st.markdown("<h1 style='color:#e2e8f0;'>⚠️ Anomaly Detection</h1>", unsafe_allow_html=True)

    if summary:
        cols = st.columns(3)
        cols[0].markdown(metric_card_html("🚨", "Total Anomalies", f"{summary['total_anomalies']:,}", "#ef4444"), unsafe_allow_html=True)
        cols[1].markdown(metric_card_html("📊", "Anomaly Rate", f"{summary['anomaly_rate_pct']:.1f}%", "#f59e0b"), unsafe_allow_html=True)
        cols[2].markdown(metric_card_html("🔍", "Clusters Affected", f"{len(summary.get('by_cluster', {}))}", "#6366f1"), unsafe_allow_html=True)

        st.markdown("")
        col1, col2 = st.columns(2)
        with col1:
            if summary.get("by_cluster"):
                cluster_data = pd.DataFrame(
                    [(f"Cluster {k}", v) for k, v in summary["by_cluster"].items()],
                    columns=["Cluster", "Count"]
                )
                fig = px.bar(cluster_data, x="Cluster", y="Count", color_discrete_sequence=["#ef4444"])
                fig.update_layout(**PLOTLY_LAYOUT, title="Anomalies by Cluster")
                st.plotly_chart(fig, use_container_width=True)
        with col2:
            if summary.get("by_hour"):
                hour_data = pd.DataFrame(
                    [(int(k), v) for k, v in summary["by_hour"].items()],
                    columns=["Hour", "Count"]
                ).sort_values("Hour")
                fig = px.bar(hour_data, x="Hour", y="Count", color_discrete_sequence=["#f59e0b"])
                fig.update_layout(**PLOTLY_LAYOUT, title="Anomalies by Hour of Day")
                st.plotly_chart(fig, use_container_width=True)

    # Interactive anomaly timeline from the anomalies parquet
    if df_anom is not None and "is_anomaly" in df_anom.columns:
        st.markdown("<div class='section-header'>📈 Interactive Anomaly Timeline</div>", unsafe_allow_html=True)
        sample_size = min(10000, len(df_anom))
        df_sample = df_anom.sample(n=sample_size, random_state=42) if len(df_anom) > sample_size else df_anom
        fig = px.scatter(
            df_sample, x=df_sample.index, y=TARGET_COLUMN,
            color="is_anomaly",
            color_discrete_map={True: "#ef4444", False: "#6366f1"},
            opacity=0.6, size_max=4,
            labels={"x": "Record Index", TARGET_COLUMN: "Usage (kWh)", "is_anomaly": "Anomaly"},
        )
        fig.update_traces(marker=dict(size=3))
        fig.update_layout(**PLOTLY_LAYOUT, title="Energy Usage Anomaly Timeline")
        st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: FEATURE IMPORTANCE
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🏭 Feature Importance":
    fi_df = load_feature_importances()

    st.markdown("<h1 style='color:#e2e8f0;'>🏭 Feature Importance Analysis</h1>", unsafe_allow_html=True)

    if fi_df is not None:
        top_n = st.slider("Top N Features", 5, min(30, len(fi_df)), 15)
        top = fi_df.head(top_n).sort_values("importance", ascending=True)

        category_colors_map = {
            "Time": "#6366f1", "Temporal (Lag/Rolling)": "#8b5cf6",
            "Power": "#06b6d4", "Emissions": "#10b981",
            "Load Type": "#f59e0b", "Cluster": "#ec4899", "Other": "#94a3b8",
        }
        colors = [category_colors_map.get(c, "#94a3b8") for c in top["category"]]

        fig = go.Figure(go.Bar(y=top["feature"], x=top["importance"], orientation="h",
                               marker=dict(color=colors)))
        fig.update_layout(**PLOTLY_LAYOUT, title=f"Top {top_n} Feature Importances", height=max(400, top_n * 28))
        st.plotly_chart(fig, use_container_width=True)

        # Grouped
        st.markdown("<div class='section-header'>📊 Importance by Category</div>", unsafe_allow_html=True)
        grouped = fi_df.groupby("category")["importance"].sum().sort_values(ascending=True).reset_index()
        g_colors = [category_colors_map.get(c, "#94a3b8") for c in grouped["category"]]
        fig = go.Figure(go.Bar(y=grouped["category"], x=grouped["importance"], orientation="h",
                               marker=dict(color=g_colors)))
        fig.update_layout(**PLOTLY_LAYOUT, title="Feature Importance by Category")
        st.plotly_chart(fig, use_container_width=True)

        # Table
        st.markdown("<div class='section-header'>📋 Full Feature Ranking</div>", unsafe_allow_html=True)
        st.dataframe(fi_df[["rank", "feature", "importance", "category", "cumulative"]].style.format(
            {"importance": "{:.4f}", "cumulative": "{:.4f}"}), use_container_width=True)
    else:
        st.warning("No feature importance data. Run `python main.py` first.")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: SEGMENTED REPORTS
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📋 Segmented Reports":
    st.markdown("<h1 style='color:#e2e8f0;'>📋 Segmented Reports</h1>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["🕐 Shift Report", "⚙️ Load Type Report", "📊 Shift × Load Pivot"])

    with tab1:
        report = load_report("shift_report.csv")
        if report is not None:
            st.dataframe(report.style.format("{:.2f}"), use_container_width=True)

            usage_col = [c for c in report.columns if "pct_of_total" in c and "Usage" in c]
            if usage_col:
                fig = px.bar(report.reset_index(), x="shift", y=usage_col[0],
                             color_discrete_sequence=["#6366f1"])
                fig.update_layout(**PLOTLY_LAYOUT, title="% of Total Usage by Shift")
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run `python main.py` to generate reports.")

    with tab2:
        report = load_report("load_type_report.csv")
        if report is not None:
            st.dataframe(report.style.format("{:.2f}"), use_container_width=True)
        else:
            st.info("Run `python main.py` to generate reports.")

    with tab3:
        pivot = load_report("shift_load_pivot.csv")
        if pivot is not None:
            st.dataframe(pivot.style.format("{:.2f}").background_gradient(cmap="YlOrRd"), use_container_width=True)

            fig = px.imshow(pivot.values, x=pivot.columns.tolist(), y=pivot.index.tolist(),
                            color_continuous_scale="YlOrRd", aspect="auto")
            fig.update_layout(**PLOTLY_LAYOUT, title="Shift × Load Type Heatmap (Mean kWh)")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Run `python main.py` to generate reports.")

    # Download buttons
    st.markdown("---")
    st.markdown("### 📥 Download Reports")
    for name in ["shift_report.csv", "load_type_report.csv", "shift_load_pivot.csv"]:
        fpath = REPORTS_DIR / name
        if fpath.exists():
            st.download_button(f"Download {name}", fpath.read_text(), file_name=name, mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE: PREDICT
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict":
    from src.predict import predict_single, CLUSTER_LABELS

    st.markdown("<h1 style='color:#e2e8f0;'>🔮 Live Energy Prediction</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#94a3b8;'>Enter operating conditions below and get an instant energy usage forecast from the trained Random Forest model.</p>", unsafe_allow_html=True)
    st.markdown("")

    # ── Input form ────────────────────────────────────────────────────────────
    with st.form("predict_form"):
        st.markdown("<div class='section-header'>⏱️ Time & Schedule</div>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)

        with col1:
            hour = st.slider("Hour of Day", min_value=0, max_value=23, value=14,
                             help="0 = midnight, 14 = 2 PM")
            minute = st.selectbox("Minute", [0, 15, 30, 45], index=2,
                                  help="15-minute intervals matching sensor cadence")

        with col2:
            month = st.selectbox("Month", list(range(1, 13)), index=5,
                                 format_func=lambda m: ["Jan","Feb","Mar","Apr","May","Jun",
                                                         "Jul","Aug","Sep","Oct","Nov","Dec"][m-1])
            day = st.number_input("Day of Month", min_value=1, max_value=31, value=15)

        with col3:
            day_of_week = st.selectbox("Day of Week",
                ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"],
                index=0)
            week_status = st.radio("Week Status", ["Weekday", "Weekend"],
                                   index=0, horizontal=True)

        st.markdown("")
        st.markdown("<div class='section-header'>⚡ Electrical Measurements</div>", unsafe_allow_html=True)
        col4, col5 = st.columns(2)

        with col4:
            load_type = st.selectbox(
                "Load Type",
                ["Light_Load", "Medium_Load", "Maximum_Load"],
                index=1,
                format_func=lambda x: x.replace("_", " "),
                help="Light: <20 kWh | Medium: 20-50 kWh | Maximum: >50 kWh"
            )
            lagging_reactive = st.number_input(
                "Lagging Reactive Power (kVarh)",
                min_value=0.0, max_value=100.0, value=13.0, step=0.5,
                help="Training range: 0 – 96.9 kVarh | Mean: 13.0"
            )
            leading_reactive = st.number_input(
                "Leading Reactive Power (kVarh)",
                min_value=0.0, max_value=30.0, value=3.9, step=0.5,
                help="Training range: 0 – 27.8 kVarh | Mean: 3.9"
            )

        with col5:
            lagging_pf = st.number_input(
                "Lagging Power Factor (%)",
                min_value=0.0, max_value=100.0, value=80.6, step=1.0,
                help="Training range: 0 – 100 | Mean: 80.6"
            )
            leading_pf = st.number_input(
                "Leading Power Factor (%)",
                min_value=0.0, max_value=100.0, value=84.4, step=1.0,
                help="Training range: 0 – 100 | Mean: 84.4"
            )
            co2 = st.number_input(
                "CO₂ Emission (tCO₂)",
                min_value=0.0, max_value=0.1, value=0.012, step=0.001,
                format="%.4f",
                help="Training range: 0 – 0.070 | Mean: 0.012"
            )

        submitted = st.form_submit_button(
            "⚡ Predict Energy Usage",
            use_container_width=True,
            type="primary",
        )

    # ── Prediction output ──────────────────────────────────────────────────────
    if submitted:
        inp = {
            "hour":             hour,
            "minute":           minute,
            "month":            month,
            "day":              int(day),
            "day_of_week":      day_of_week,
            "week_status":      week_status,
            "load_type":        load_type,
            "lagging_reactive": lagging_reactive,
            "leading_reactive": leading_reactive,
            "lagging_pf":       lagging_pf,
            "leading_pf":       leading_pf,
            "co2":              co2,
        }

        with st.spinner("Running inference..."):
            try:
                result = predict_single(inp)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()

        # Validation warnings
        for w in result["warnings"]:
            st.warning(f"⚠️ {w}")

        st.markdown("")
        st.markdown("<div class='section-header'>📊 Prediction Results</div>", unsafe_allow_html=True)

        # ── Main result cards ──────────────────────────────────────────────────
        res_col1, res_col2, res_col3 = st.columns([2, 1.5, 1.5])

        with res_col1:
            kwh = result["predicted_kwh"]
            st.markdown(
                f"""
                <div style='background:linear-gradient(135deg,#1e293b,#0f172a);
                            border:1px solid #6366f1; border-radius:16px;
                            padding:32px; text-align:center;'>
                    <div style='font-size:3.5rem; font-weight:800;
                                color:#6366f1; line-height:1;'>{kwh:.2f}</div>
                    <div style='font-size:1.1rem; color:#94a3b8;
                                margin-top:8px; font-weight:500;'>kWh Predicted</div>
                    <div style='font-size:0.8rem; color:#475569;
                                margin-top:6px;'>Training range: 0 – 157.18 kWh</div>
                </div>""",
                unsafe_allow_html=True
            )

        with res_col2:
            cid   = result["cluster_id"]
            clbl  = result["cluster_label"]
            ccol  = result["cluster_color"]
            cdist = result["distance_to_centroid"]
            st.markdown(
                f"""
                <div style='background:#1e293b; border:1px solid {ccol};
                            border-radius:16px; padding:24px; text-align:center;
                            height:100%;'>
                    <div style='font-size:2.2rem; font-weight:700;
                                color:{ccol};'>Cluster {cid}</div>
                    <div style='font-size:1rem; color:#e2e8f0;
                                margin-top:6px;'>{clbl}</div>
                    <div style='font-size:0.8rem; color:#64748b;
                                margin-top:10px;'>Distance to centroid</div>
                    <div style='font-size:1.4rem; font-weight:600;
                                color:#94a3b8;'>{cdist:.3f}</div>
                </div>""",
                unsafe_allow_html=True
            )

        with res_col3:
            is_anom = result["is_anomaly"]
            anom_color = "#ef4444" if is_anom else "#10b981"
            anom_icon  = "🚨" if is_anom else "✅"
            anom_label = "ANOMALOUS" if is_anom else "NORMAL"
            anom_score = result["anomaly_score"]
            st.markdown(
                f"""
                <div style='background:#1e293b; border:2px solid {anom_color};
                            border-radius:16px; padding:24px; text-align:center;
                            height:100%;'>
                    <div style='font-size:2.5rem;'>{anom_icon}</div>
                    <div style='font-size:1.2rem; font-weight:700;
                                color:{anom_color}; margin-top:4px;'>{anom_label}</div>
                    <div style='font-size:0.75rem; color:#64748b;
                                margin-top:10px;'>IForest Score</div>
                    <div style='font-size:1.2rem; color:#94a3b8;
                                font-weight:600;'>{anom_score:.3f}</div>
                </div>""",
                unsafe_allow_html=True
            )

        # ── Anomaly warning banner ─────────────────────────────────────────────
        if is_anom:
            methods = []
            if result["is_anomaly_centroid"]:
                methods.append(f"Centroid Distance ({result['distance_to_centroid']:.2f} > threshold {result['centroid_threshold']:.2f})")
            if result["is_anomaly_iforest"]:
                methods.append(f"Isolation Forest (score: {result['anomaly_score']:.3f})")
            st.markdown(
                f"""
                <div style='background:linear-gradient(135deg,#7f1d1d,#450a0a);
                            border:1px solid #ef4444; border-radius:12px;
                            padding:16px 24px; margin-top:16px;'>
                    <b style='color:#fca5a5; font-size:1rem;'>⚠️ Anomaly Detected</b>
                    <p style='color:#fca5a5; margin:4px 0 0; font-size:0.85rem;'>
                        This operating condition is flagged as abnormal by:
                        <b>{'</b> and <b>'.join(methods)}</b>.<br>
                        Review equipment settings — potential energy waste or fault condition.
                    </p>
                </div>""",
                unsafe_allow_html=True
            )
        else:
            st.success("✅ Operating conditions look normal — no anomaly detected.")

        # ── Engineered feature breakdown (collapsible) ─────────────────────────
        st.markdown("")
        with st.expander("🔍 View Engineered Feature Vector", expanded=False):
            feat_df = pd.DataFrame([
                {"Feature": k, "Value": round(v, 5) if isinstance(v, float) else v}
                for k, v in result["feature_row"].items()
            ])
            st.dataframe(feat_df, use_container_width=True, height=600)
            st.caption(
                "Lag/rolling features (usage_lag_1/2/4, usage_rolling_mean_4, "
                "usage_rolling_std_4) use the training-set mean as a fallback "
                "because a single-point prediction has no prior time-series context."
            )

    else:
        # Placeholder before prediction
        st.markdown(
            """
            <div style='background:#1e293b; border:1px dashed #334155;
                        border-radius:16px; padding:48px; text-align:center;
                        color:#475569;'>
                <div style='font-size:3rem;'>🔮</div>
                <div style='font-size:1.1rem; margin-top:12px;'>
                    Fill in the operating conditions above and click
                    <b style='color:#6366f1;'>Predict Energy Usage</b>
                </div>
            </div>""",
            unsafe_allow_html=True
        )
