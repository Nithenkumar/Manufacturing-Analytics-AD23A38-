"""
Utility functions -- Shared helpers for plotting, metrics, and formatting.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.config import COLORS


def format_number(n: float, decimals: int = 2) -> str:
    """Format a number with commas and specified decimal places."""
    if abs(n) >= 1_000_000:
        return f"{n/1_000_000:,.{decimals}f}M"
    elif abs(n) >= 1_000:
        return f"{n/1_000:,.{decimals}f}K"
    else:
        return f"{n:,.{decimals}f}"


def dark_figure(figsize=(10, 6)):
    """Create a matplotlib figure with a dark theme."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor(COLORS["bg_dark"])
    ax.set_facecolor(COLORS["bg_card"])
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color("#334155")
    return fig, ax


def style_axis(ax, xlabel=None, ylabel=None, title=None):
    """Apply consistent styling to an axis."""
    if xlabel:
        ax.set_xlabel(xlabel, color=COLORS["text"])
    if ylabel:
        ax.set_ylabel(ylabel, color=COLORS["text"])
    if title:
        ax.set_title(title, color=COLORS["text"], fontsize=14, fontweight="bold")
    ax.tick_params(colors=COLORS["text"])
    for spine in ax.spines.values():
        spine.set_color("#334155")


def get_streamlit_css() -> str:
    """Return custom CSS for the Streamlit dashboard."""
    return """
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

        /* Global */
        .stApp {
            font-family: 'Inter', sans-serif;
        }

        /* Dark background */
        .stApp, .main .block-container {
            background-color: #0f172a;
            color: #e2e8f0;
        }

        /* Sidebar */
        section[data-testid="stSidebar"] {
            background-color: #1e293b;
            border-right: 1px solid #334155;
        }

        section[data-testid="stSidebar"] .stMarkdown {
            color: #e2e8f0;
        }

        /* Metric cards */
        .metric-card {
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.9), rgba(15, 23, 42, 0.9));
            backdrop-filter: blur(10px);
            border: 1px solid rgba(99, 102, 241, 0.2);
            border-radius: 16px;
            padding: 24px;
            text-align: center;
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }

        .metric-card:hover {
            transform: translateY(-4px);
            box-shadow: 0 8px 25px rgba(99, 102, 241, 0.15);
        }

        .metric-value {
            font-size: 2rem;
            font-weight: 700;
            background: linear-gradient(135deg, #6366f1, #06b6d4);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 8px 0;
        }

        .metric-label {
            font-size: 0.85rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 500;
        }

        .metric-icon {
            font-size: 1.8rem;
            margin-bottom: 4px;
        }

        /* Section headers */
        .section-header {
            font-size: 1.5rem;
            font-weight: 700;
            color: #e2e8f0;
            margin: 2rem 0 1rem 0;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid rgba(99, 102, 241, 0.3);
        }

        /* Plotly chart containers */
        .stPlotlyChart {
            border-radius: 12px;
            overflow: hidden;
        }

        /* DataFrames */
        .stDataFrame {
            border-radius: 12px;
            overflow: hidden;
        }

        /* Hide default Streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
        }

        .stTabs [data-baseweb="tab"] {
            background-color: #1e293b;
            border-radius: 8px;
            color: #94a3b8;
            border: 1px solid #334155;
            padding: 8px 16px;
        }

        .stTabs [aria-selected="true"] {
            background-color: #6366f1 !important;
            color: white !important;
            border-color: #6366f1 !important;
        }
    </style>
    """


def metric_card_html(icon: str, label: str, value: str, color: str = "#6366f1") -> str:
    """Generate HTML for a glassmorphism metric card."""
    return f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-value" style="background: linear-gradient(135deg, {color}, #06b6d4);
             -webkit-background-clip: text; -webkit-text-fill-color: transparent;">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """
