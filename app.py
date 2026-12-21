"""
app.py
------
Retail Sales Analysis and Prediction Using Machine Learning
Interactive Streamlit dashboard built with Pandas, NumPy, Matplotlib,
Seaborn, Plotly, and Scikit-learn.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

from data_analysis import (
    calculate_kpis,
    clean_dataset,
    detect_columns,
    ensure_sample_csv,
    generate_business_insights,
    generate_sample_dataset,
    get_category_sales,
    get_monthly_sales,
    get_product_sales,
    get_region_category_sales,
    get_region_sales,
    get_seasonality_profile,
    get_weekday_sales,
    get_yearly_sales,
    inspect_data_quality,
    load_dataset,
    standardize_dataframe,
)
from model import FREQ_CONFIG, SalesModelResult, train_and_forecast


# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Retail Sales Analysis & Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = BASE_DIR / "data.csv"

PALETTE = ["#4F46E5", "#0D9488", "#F59E0B", "#0EA5E9", "#F43F5E", "#8B5CF6", "#10B981"]

CUSTOM_CSS = """
<style>
    /* Global spacing & clean background */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(125deg, #0F172A 0%, #1E293B 48%, #4F46E5 100%);
        border-radius: 16px;
        padding: 1.65rem 2rem;
        color: #FFFFFF;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 28px -12px rgba(15, 23, 42, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        border-radius: 999px;
        padding: 0.22rem 0.78rem;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: rgba(241, 245, 249, 0.88);
        margin: 0;
    }

    /* KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid var(--accent, #4F46E5);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        box-shadow: 0 4px 14px -6px rgba(15, 23, 42, 0.09);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.2;
        margin-bottom: 0.28rem;
        word-break: break-word;
    }
    .kpi-sub {
        font-size: 0.80rem;
        color: #475569;
    }
    .kpi-pos { color: #059669; font-weight: 700; }
    .kpi-neg { color: #DC2626; font-weight: 700; }

    /* Section Header */
    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0.9rem 0 0.5rem 0;
        padding-bottom: 0.25rem;
        border-bottom: 2px solid #E2E8F0;
    }

    /* Insight cards */
    .insight-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid var(--accent, #4F46E5);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.85rem;
        box-shadow: 0 3px 10px -6px rgba(15, 23, 42, 0.08);
    }
    .insight-cat {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--accent, #4F46E5);
        margin-bottom: 0.2rem;
    }
    .insight-title {
        font-size: 1.01rem;
        font-weight: 700;
        color: #0F172A;
        margin-bottom: 0.3rem;
    }
    .insight-detail {
        font-size: 0.89rem;
        color: #334155;
        margin-bottom: 0.35rem;
        line-height: 1.45;
    }
    .insight-action {
        font-size: 0.84rem;
        color: #0F766E;
        background: #F0FDFA;
        border-radius: 8px;
        padding: 0.4rem 0.65rem;
        border: 1px solid #CCFBF1;
    }

    /* Sidebar polish */
    [data-testid="stSidebar"] {
        background: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-brand {
        background: linear-gradient(135deg, #0F172A, #4F46E5);
        color: #FFFFFF;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.9rem;
    }
    .sidebar-brand h3 {
        margin: 0;
        font-size: 1.02rem;
        font-weight: 800;
        color: #FFFFFF;
    }
    .sidebar-brand p {
        margin: 0.2rem 0 0 0;
        font-size: 0.76rem;
        color: rgba(255, 255, 255, 0.82);
    }
    .status-pill {
        background: #EEF2FF;
        border: 1px solid #C7D2FE;
        color: #3730A3;
        border-radius: 8px;
        padding: 0.45rem 0.7rem;
        font-size: 0.79rem;
        margin-top: 0.35rem;
    }
    .metric-note {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        font-size: 0.86rem;
        color: #334155;
        margin-bottom: 0.8rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Formatting & UI Helper Functions
# ---------------------------------------------------------------------------
def fmt_currency(value: float, decimals: int = 0) -> str:
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if decimals == 0:
        return f"${value:,.0f}"
    return f"${value:,.{decimals}f}"


def render_hero(title: str, subtitle: str, badge: str = "Retail Analytics • Machine Learning") -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{badge}</div>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, accent: str = "#4F46E5") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="--accent: {accent};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380, show_legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=48, b=20),
        title_font=dict(size=15, color="#0F172A"),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#334155", size=12),
        showlegend=show_legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified" if show_legend else "closest",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor="#CBD5E1")
    return fig


def show_plotly(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch")


@st.cache_data(show_spinner=False)
def get_sample_csv_bytes() -> bytes:
    path = ensure_sample_csv(SAMPLE_CSV_PATH)
    return path.read_bytes()


@st.cache_data(show_spinner=False)
def load_sample_df() -> pd.DataFrame:
    path = ensure_sample_csv(SAMPLE_CSV_PATH)
    return load_dataset(path)


@st.cache_data(show_spinner=False)
def cached_train_forecast(
    std_df: pd.DataFrame,
    frequency: str,
    test_ratio: float,
    n_estimators: int,
    max_depth: int,
    forecast_periods: int,
) -> SalesModelResult:
    return train_and_forecast(
        std_df=std_df,
        frequency=frequency,
        test_ratio=test_ratio,
        n_estimators=n_estimators,
        max_depth=max_depth,
        forecast_periods=forecast_periods,
    )


def render_cleaning_report(report: Dict) -> None:
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Rows Retained",
            f"{report['rows_after']:,}",
            f"From {report['rows_before']:,} raw rows",
            "#4F46E5",
        )
    with c2:
        render_kpi_card(
            "Missing Fixed",
            f"{report['missing_before'] - report['missing_after']:,}",
            f"{report['missing_after']} remaining missing cells",
            "#0D9488",
        )
    with c3:
        render_kpi_card(
            "Duplicates Removed",
            f"{report['duplicates_removed']:,}",
            f"Detected {report['duplicates_before']:,} duplicate rows",
            "#F59E0B",
        )
    with c4:
        extra = report["reconstructed_sales"]
        note = f"{extra} sales values recalculated" if extra > 0 else f"Strategy: {report['strategy'].split('(')[0].strip()}"
        render_kpi_card(
            "Invalid Dropped",
            f"{report['invalid_dates_removed'] + report['non_positive_removed'] + report['rows_dropped_na']:,}",
            note,
            "#0EA5E9",
        )


# ---------------------------------------------------------------------------
# Sidebar: Navigation & Data Source
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <h3>Retail Sales Analytics</h3>
            <p>EDA &amp; Random Forest Forecasting</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        options=[
            "Overview Dashboard",
            "Dataset & Cleaning",
            "Sales Analysis & EDA",
            "ML Sales Prediction",
            "Insights & Conclusions",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("#### Data Source")
    uploaded_file = st.file_uploader(
        "Upload Retail CSV Dataset",
        type=["csv"],
        help="Upload any retail sales CSV containing at least a Sales column (plus Date, Product, Category, Region recommended).",
    )

    try:
        sample_bytes = get_sample_csv_bytes()
        st.download_button(
            label="Download Sample data.csv",
            data=sample_bytes,
            file_name="data.csv",
            mime="text/csv",
            width="stretch",
        )
    except Exception as exc:
        st.warning(f"Sample CSV unavailable: {exc}")

    # Load active dataset
    try:
        if uploaded_file is not None:
            raw_df = load_dataset(uploaded_file)
            dataset_name = uploaded_file.name
            source_sig = f"upload:{uploaded_file.name}:{uploaded_file.size}"
        else:
            raw_df = load_sample_df()
            dataset_name = "data.csv (Sample Dataset)"
            source_sig = f"sample:{len(raw_df)}:{len(raw_df.columns)}"
    except Exception as exc:
        st.error(f"Could not read dataset: {exc}")
        st.info("Falling back to an auto-generated sample dataset.")
        raw_df = generate_sample_dataset(n_rows=1800, seed=42, include_noise=True)
        dataset_name = "Generated Sample Dataset"
        source_sig = "fallback_generated"

    st.markdown(
        f"""
        <div class="status-pill">
            <strong>Active Dataset:</strong> {dataset_name}<br>
            <strong>Shape:</strong> {len(raw_df):,} rows × {len(raw_df.columns)} cols
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.caption(
        "Built with Python, Streamlit, Pandas, NumPy, Matplotlib, Seaborn, Plotly & Scikit-learn."
    )


# ---------------------------------------------------------------------------
# Session State Management for Column Mapping & Cleaning Options
# ---------------------------------------------------------------------------
if st.session_state.get("dataset_sig") != source_sig:
    st.session_state["dataset_sig"] = source_sig
    st.session_state["col_map"] = detect_columns(raw_df)
    st.session_state["drop_duplicates"] = True
    st.session_state["missing_strategy"] = "Smart Fill (Median / Mode)"
    st.session_state["remove_non_positive"] = True

col_map: Dict[str, Optional[str]] = dict(st.session_state["col_map"])
quality_before = inspect_data_quality(raw_df)

# Clean dataset using current settings
try:
    cleaned_df, cleaning_report = clean_dataset(
        raw_df,
        drop_duplicates=st.session_state["drop_duplicates"],
        missing_strategy=st.session_state["missing_strategy"],
        remove_non_positive_sales=st.session_state["remove_non_positive"],
        col_map=col_map,
    )
except Exception as exc:
    st.error(f"Data cleaning failed: {exc}")
    st.stop()

# Ensure a valid Sales column is mapped before analysis
if not col_map.get("sales") or col_map["sales"] not in cleaned_df.columns:
    render_hero(
        "Column Mapping Required",
        "Please map a numeric Sales / Revenue column to unlock charts and ML predictions.",
    )
    numeric_cols = list(raw_df.select_dtypes(include=[np.number]).columns)
    all_cols = list(raw_df.columns)
    chosen_sales = st.selectbox(
        "Select your Sales / Revenue column",
        options=numeric_cols if numeric_cols else all_cols,
    )
    if st.button("Apply Sales Mapping", type="primary"):
        st.session_state["col_map"]["sales"] = chosen_sales
        st.rerun()
    st.stop()

try:
    std_df = standardize_dataframe(cleaned_df, col_map)
except Exception as exc:
    st.error(f"Failed to prepare dataset for analysis: {exc}")
    st.stop()

has_date = bool(std_df["_has_date"].any())
kpis_all = calculate_kpis(std_df)


# ---------------------------------------------------------------------------
# PAGE 1: OVERVIEW DASHBOARD
# ---------------------------------------------------------------------------
if page == "Overview Dashboard":
    render_hero(
        "Retail Sales Analysis & Prediction",
        "Executive dashboard summarizing revenue performance, customer demand trends, and Random Forest forecasts.",
        badge="Executive Overview",
    )

    # KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        yoy = kpis_all["yoy_growth"]
        if yoy is not None:
            cls = "kpi-pos" if yoy >= 0 else "kpi-neg"
            arrow = "▲" if yoy >= 0 else "▼"
            sub = f'<span class="{cls}">{arrow} {abs(yoy):.1f}% YoY</span> vs previous year'
        else:
            sub = f"Across {kpis_all['total_items']:,} line items"
        render_kpi_card("Total Revenue", fmt_currency(kpis_all["total_sales"], 0), sub, "#4F46E5")

    with c2:
        sub_ord = f"{int(kpis_all['total_quantity']):,} total units sold"
        render_kpi_card("Total Orders", f"{kpis_all['total_orders']:,}", sub_ord, "#0D9488")

    with c3:
        sub_aov = (
            f"Profit margin: <strong>{kpis_all['profit_margin']:.1f}%</strong>"
            if kpis_all["profit_margin"] is not None
            else f"Avg line-item sale: {fmt_currency(kpis_all['avg_item_sale'], 2)}"
        )
        render_kpi_card("Average Order Value", fmt_currency(kpis_all["avg_order_value"], 2), sub_aov, "#F59E0B")

    with c4:
        best_p = kpis_all["best_product"]
        display_p = best_p if len(best_p) <= 22 else best_p[:20] + "…"
        sub_p = f"{fmt_currency(kpis_all['best_product_sales'], 0)} • Top Cat: {kpis_all['top_category']}"
        render_kpi_card("Best-Selling Product", display_p, sub_p, "#0EA5E9")

    # Data period & cleaning status bar
    if kpis_all["date_min"] is not None and kpis_all["date_max"] is not None:
        period_text = f"{kpis_all['date_min'].strftime('%b %d, %Y')} → {kpis_all['date_max'].strftime('%b %d, %Y')}"
    else:
        period_text = "No date column detected"
    st.markdown(
        f"""
        <div class="metric-note">
            <strong>Dataset Span:</strong> {period_text} &nbsp;|&nbsp;
            <strong>Records Analyzed:</strong> {cleaning_report['rows_after']:,} clean rows
            ({cleaning_report['duplicates_removed']} duplicates removed, {cleaning_report['missing_before'] - cleaning_report['missing_after']} missing cells resolved) &nbsp;|&nbsp;
            <strong>Top Region:</strong> {kpis_all['top_region']} ({fmt_currency(kpis_all['top_region_sales'], 0)})
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row 1: Monthly Sales Trend + Category Distribution Pie
    col_left, col_right = st.columns([1.65, 1])

    with col_left:
        monthly_df = get_monthly_sales(std_df)
        if not monthly_df.empty:
            fig_m = go.Figure()
            fig_m.add_trace(
                go.Scatter(
                    x=monthly_df["Date"],
                    y=monthly_df["Sales"],
                    mode="lines+markers",
                    name="Monthly Sales",
                    line=dict(color="#4F46E5", width=2.8),
                    marker=dict(size=6, color="#4F46E5"),
                    fill="tozeroy",
                    fillcolor="rgba(79, 70, 229, 0.10)",
                    hovertemplate="%{x|%b %Y}<br>Sales: $%{y:,.2f}<extra></extra>",
                )
            )
            fig_m.add_trace(
                go.Scatter(
                    x=monthly_df["Date"],
                    y=monthly_df["Rolling 3M Avg"],
                    mode="lines",
                    name="3-Month Avg",
                    line=dict(color="#F59E0B", width=2, dash="dash"),
                    hovertemplate="%{x|%b %Y}<br>3M Avg: $%{y:,.2f}<extra></extra>",
                )
            )
            fig_m.update_layout(title="Monthly Sales Trend", yaxis_title="Sales ($)")
            show_plotly(style_plotly(fig_m, height=370))
        else:
            st.info("Map a valid Date column on the 'Dataset & Cleaning' page to view monthly sales trends.")

    with col_right:
        cat_df = get_category_sales(std_df)
        fig_cat = px.pie(
            cat_df,
            values="Sales",
            names="Category",
            hole=0.52,
            color_discrete_sequence=PALETTE,
            title="Category-wise Sales Share",
        )
        fig_cat.update_traces(
            textposition="inside",
            textinfo="percent+label",
            hovertemplate="%{label}<br>Sales: $%{value:,.2f}<br>Share: %{percent}<extra></extra>",
        )
        show_plotly(style_plotly(fig_cat, height=370, show_legend=False))

    # Row 2: Top 6 Products + Region-wise Bar
    col_p, col_r = st.columns([1.25, 1])

    with col_p:
        top_prod = get_product_sales(std_df, top_n=7).sort_values("Sales", ascending=True)
        fig_prod = px.bar(
            top_prod,
            x="Sales",
            y="Product",
            orientation="h",
            color="Category",
            color_discrete_sequence=PALETTE,
            text=top_prod["Sales"].map(lambda v: fmt_currency(v, 0)),
            title="Top-Selling Products by Revenue",
        )
        fig_prod.update_traces(textposition="outside", hovertemplate="%{y}<br>Sales: $%{x:,.2f}<extra></extra>")
        fig_prod.update_layout(xaxis_title="Sales ($)", yaxis_title="")
        show_plotly(style_plotly(fig_prod, height=360, show_legend=True))

    with col_r:
        reg_df = get_region_sales(std_df)
        fig_reg = px.bar(
            reg_df,
            x="Region",
            y="Sales",
            color="Region",
            color_discrete_sequence=PALETTE,
            text=reg_df["Sales"].map(lambda v: fmt_currency(v, 0)),
            title="Region-wise Sales Performance",
        )
        fig_reg.update_traces(textposition="outside", hovertemplate="%{x}<br>Sales: $%{y:,.2f}<extra></extra>")
        fig_reg.update_layout(yaxis_title="Sales ($)", xaxis_title="")
        show_plotly(style_plotly(fig_reg, height=360, show_legend=False))

    # Quick ML Forecast Snapshot
    st.markdown('<div class="section-title">Quick Sales Forecast Preview (Random Forest)</div>', unsafe_allow_html=True)
    if has_date:
        try:
            n_months = int(std_df["_year_month"].nunique())
            default_freq = "Monthly" if n_months >= 14 else "Weekly"
            horizon = 6 if default_freq == "Monthly" else 8
            preview_res = cached_train_forecast(std_df, default_freq, 0.2, 200, 10, horizon)
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi_card("Model R² Score", f"{preview_res.metrics['r2']:.3f}", f"{default_freq} test set ({preview_res.test_size} pts)", "#4F46E5")
            with m2:
                render_kpi_card("MAPE / RMSE", f"{preview_res.metrics['mape']:.1f}%", f"RMSE: {fmt_currency(preview_res.metrics['rmse'], 0)}", "#0D9488")
            with m3:
                fc_sum = float(preview_res.future_forecast_df["Predicted Sales"].sum())
                render_kpi_card(
                    f"Next {horizon} {FREQ_CONFIG[default_freq]['unit_label'].title()}",
                    fmt_currency(fc_sum, 0),
                    "Projected cumulative sales",
                    "#F59E0B",
                )
            with m4:
                fc_avg = float(preview_res.future_forecast_df["Predicted Sales"].mean())
                render_kpi_card(
                    f"Avg Forecast / {default_freq[:-2] if default_freq.endswith('ly') else default_freq}",
                    fmt_currency(fc_avg, 0),
                    "Open ML tab to customize",
                    "#0EA5E9",
                )
        except ValueError as err:
            st.info(f"Forecast preview unavailable for this dataset: {err}")
    else:
        st.info("Upload a dataset with a Date column to generate future sales predictions.")

    # Top 3 Business Insights
    st.markdown('<div class="section-title">Key Business Insights</div>', unsafe_allow_html=True)
    quick_insights = generate_business_insights(std_df, kpis_all)[:3]
    for i, ins in enumerate(quick_insights):
        accent = PALETTE[i % len(PALETTE)]
        st.markdown(
            f"""
            <div class="insight-card" style="--accent: {accent};">
                <div class="insight-cat">{ins['category']}</div>
                <div class="insight-title">{ins['title']}</div>
                <div class="insight-detail">{ins['detail']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# PAGE 2: DATASET & CLEANING
# ---------------------------------------------------------------------------
elif page == "Dataset & Cleaning":
    render_hero(
        "Dataset Upload, Inspection & Cleaning",
        "Inspect raw data quality, handle missing values and duplicates, map custom CSV columns, and export the cleaned dataset.",
        badge="Data Preparation",
    )

    tab_quality, tab_map, tab_preview = st.tabs(
        ["🧹 Data Cleaning Pipeline", "🧭 Column Mapping", "📋 Dataset Table"]
    )

    with tab_quality:
        st.markdown('<div class="section-title">Raw Dataset Quality Summary</div>', unsafe_allow_html=True)
        q1, q2, q3, q4 = st.columns(4)
        with q1:
            render_kpi_card("Raw Rows", f"{quality_before['rows']:,}", f"{quality_before['columns']} columns detected", "#4F46E5")
        with q2:
            render_kpi_card("Missing Cells", f"{quality_before['total_missing']:,}", f"Across {quality_before['rows_with_missing']:,} rows", "#F43F5E")
        with q3:
            render_kpi_card("Duplicate Rows", f"{quality_before['duplicate_rows']:,}", "Exact matching records", "#F59E0B")
        with q4:
            completeness = 100.0 * (1 - quality_before["total_missing"] / max(quality_before["rows"] * quality_before["columns"], 1))
            render_kpi_card("Completeness", f"{completeness:.2f}%", "Non-null cell ratio", "#0D9488")

        st.markdown('<div class="section-title">Cleaning Controls</div>', unsafe_allow_html=True)
        ctrl1, ctrl2, ctrl3 = st.columns(3)
        with ctrl1:
            new_drop_dup = st.checkbox(
                "Remove Duplicate Rows",
                value=st.session_state["drop_duplicates"],
            )
        with ctrl2:
            strategies = [
                "Smart Fill (Median / Mode)",
                "Drop Rows with Missing Values",
                "Fill Numeric with Zero",
            ]
            new_strategy = st.selectbox(
                "Missing Value Handling",
                options=strategies,
                index=strategies.index(st.session_state["missing_strategy"]),
                help="Smart Fill reconstructs missing Sales from Quantity × Unit Price × (1 − Discount) when available, then fills numeric cols with median and text cols with mode.",
            )
        with ctrl3:
            new_remove_nonpos = st.checkbox(
                "Remove Non-Positive Sales (≤ 0)",
                value=st.session_state["remove_non_positive"],
            )

        if (
            new_drop_dup != st.session_state["drop_duplicates"]
            or new_strategy != st.session_state["missing_strategy"]
            or new_remove_nonpos != st.session_state["remove_non_positive"]
        ):
            st.session_state["drop_duplicates"] = new_drop_dup
            st.session_state["missing_strategy"] = new_strategy
            st.session_state["remove_non_positive"] = new_remove_nonpos
            st.rerun()

        st.markdown('<div class="section-title">After Cleaning Results</div>', unsafe_allow_html=True)
        render_cleaning_report(cleaning_report)

        col_tbl, col_chart = st.columns([1.2, 1])
        with col_tbl:
            st.markdown("##### Column-wise Missing Values (Raw Data)")
            st.dataframe(quality_before["missing_table"], width="stretch", hide_index=True)

        with col_chart:
            miss_nonzero = quality_before["missing_table"]
            miss_nonzero = miss_nonzero[miss_nonzero["Missing Count"] > 0]
            if not miss_nonzero.empty:
                fig_miss = px.bar(
                    miss_nonzero,
                    x="Missing Count",
                    y="Column",
                    orientation="h",
                    color_discrete_sequence=["#F43F5E"],
                    title="Missing Values by Column (Before Cleaning)",
                    text="Missing Count",
                )
                fig_miss.update_traces(textposition="outside")
                show_plotly(style_plotly(fig_miss, height=320, show_legend=False))
            else:
                st.success("Great news! No missing values were detected in the raw dataset.")

        cleaned_csv_bytes = cleaned_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="⬇️ Download Cleaned Dataset (CSV)",
            data=cleaned_csv_bytes,
            file_name="cleaned_retail_sales.csv",
            mime="text/csv",
            type="primary",
        )

    with tab_map:
        st.markdown(
            "Automatically detected columns are shown below. Adjust any mapping if your CSV uses custom column headers."
        )
        col_options = ["— None —"] + list(raw_df.columns)
        fields = [
            ("sales", "Sales / Revenue (Required)", "Primary numeric metric analyzed and predicted."),
            ("date", "Order Date (Recommended)", "Used for monthly trends, seasonality, and ML forecasting."),
            ("order_id", "Order ID", "Used to count unique orders and Average Order Value."),
            ("product", "Product Name", "Used for best-selling product rankings."),
            ("category", "Category", "Used for category distribution charts."),
            ("region", "Region / Location", "Used for regional comparison charts."),
            ("quantity", "Quantity", "Units sold per transaction row."),
            ("unit_price", "Unit Price", "Used to reconstruct missing sales if available."),
            ("discount", "Discount", "Discount rate applied to the sale."),
            ("profit", "Profit", "Used for margin and profitability insights."),
        ]

        new_map: Dict[str, Optional[str]] = dict(col_map)
        c_left, c_right = st.columns(2)
        for idx, (key, label, help_txt) in enumerate(fields):
            current = col_map.get(key)
            default_index = col_options.index(current) if current in col_options else 0
            target_col = c_left if idx % 2 == 0 else c_right
            with target_col:
                selected = st.selectbox(label, options=col_options, index=default_index, help=help_txt, key=f"map_{key}")
                new_map[key] = None if selected == "— None —" else selected

        if st.button("Apply Column Mapping", type="primary"):
            if not new_map.get("sales"):
                st.error("Please select a valid Sales / Revenue column.")
            else:
                st.session_state["col_map"] = new_map
                st.success("Column mapping updated!")
                st.rerun()

    with tab_preview:
        view_choice = st.radio("View Dataset", ["Cleaned Dataset", "Raw Dataset"], horizontal=True)
        display_df = cleaned_df if view_choice == "Cleaned Dataset" else raw_df

        search_col, rows_col = st.columns([2, 1])
        with search_col:
            search_term = st.text_input("Filter rows (search any text value)", placeholder="e.g., Electronics, North, ORD-...")
        with rows_col:
            max_rows = st.slider("Max rows to preview", min_value=20, max_value=min(1000, max(20, len(display_df))), value=min(100, len(display_df)), step=20)

        filtered_preview = display_df
        if search_term.strip():
            mask = filtered_preview.astype(str).apply(
                lambda col: col.str.contains(search_term.strip(), case=False, na=False)
            ).any(axis=1)
            filtered_preview = filtered_preview[mask]

        st.caption(f"Showing {min(len(filtered_preview), max_rows):,} of {len(filtered_preview):,} matching rows.")
        st.dataframe(filtered_preview.head(max_rows), width="stretch", hide_index=True)

        with st.expander("View Statistical Summary (describe)"):
            st.dataframe(display_df.describe(include="all").T.astype(str), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 3: SALES ANALYSIS & EDA
# ---------------------------------------------------------------------------
elif page == "Sales Analysis & EDA":
    render_hero(
        "Exploratory Sales Analysis & Visualizations",
        "Slice revenue by year, region, and category with interactive Plotly charts and statistical Matplotlib/Seaborn visuals.",
        badge="Interactive EDA",
    )

    # Dynamic In-Page Filters
    with st.expander("Interactive Filters", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        filtered = std_df.copy()

        with f1:
            if has_date:
                years = sorted(filtered["_year"].dropna().astype(int).unique().tolist())
                sel_years = st.multiselect("Year", options=years, default=years)
                if sel_years:
                    filtered = filtered[filtered["_year"].isin(sel_years)]
            else:
                st.caption("No date column for Year filter")

        with f2:
            regions = sorted(filtered["_region"].dropna().unique().tolist())
            sel_regions = st.multiselect("Region", options=regions, default=regions)
            if sel_regions:
                filtered = filtered[filtered["_region"].isin(sel_regions)]

        with f3:
            categories = sorted(filtered["_category"].dropna().unique().tolist())
            sel_categories = st.multiselect("Category", options=categories, default=categories)
            if sel_categories:
                filtered = filtered[filtered["_category"].isin(sel_categories)]

        with f4:
            if has_date:
                min_d = std_df["_date"].dropna().min().date()
                max_d = std_df["_date"].dropna().max().date()
                date_range = st.date_input("Date Range", value=(min_d, max_d), min_value=min_d, max_value=max_d)
                if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
                    filtered = filtered[
                        (filtered["_date"].dt.date >= date_range[0])
                        & (filtered["_date"].dt.date <= date_range[1])
                    ]

    if filtered.empty:
        st.warning("No records match your current filters. Please broaden your selection.")
        st.stop()

    kpis = calculate_kpis(filtered)

    # Filtered KPI Strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Filtered Revenue", fmt_currency(kpis["total_sales"], 0), f"{kpis['total_items']:,} items sold", "#4F46E5")
    with k2:
        render_kpi_card("Total Orders", f"{kpis['total_orders']:,}", f"Avg order: {fmt_currency(kpis['avg_order_value'], 2)}", "#0D9488")
    with k3:
        render_kpi_card("Top Category", kpis["top_category"], fmt_currency(kpis["top_category_sales"], 0), "#F59E0B")
    with k4:
        render_kpi_card("Top Region", kpis["top_region"], fmt_currency(kpis["top_region_sales"], 0), "#0EA5E9")

    eda_tabs = st.tabs([
        "📈 Time Trends",
        "🛍️ Products & Categories",
        "🗺️ Regional Analysis",
        "📊 Statistical Plots (Matplotlib / Seaborn)",
    ])

    with eda_tabs[0]:
        monthly_df = get_monthly_sales(filtered)
        yearly_df = get_yearly_sales(filtered)
        season_df = get_seasonality_profile(filtered)
        weekday_df = get_weekday_sales(filtered)

        if not monthly_df.empty:
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Bar(
                    x=monthly_df["Date"],
                    y=monthly_df["Sales"],
                    name="Monthly Sales",
                    marker_color="rgba(79, 70, 229, 0.72)",
                    hovertemplate="%{x|%b %Y}<br>Sales: $%{y:,.2f}<extra></extra>",
                )
            )
            fig_trend.add_trace(
                go.Scatter(
                    x=monthly_df["Date"],
                    y=monthly_df["Rolling 3M Avg"],
                    mode="lines+markers",
                    name="3-Month Moving Avg",
                    line=dict(color="#F59E0B", width=3),
                    hovertemplate="%{x|%b %Y}<br>3M Avg: $%{y:,.2f}<extra></extra>",
                )
            )
            fig_trend.update_layout(title="Monthly Sales Trends & 3-Month Moving Average", yaxis_title="Sales ($)")
            show_plotly(style_plotly(fig_trend, height=390))

            t1, t2 = st.columns(2)
            with t1:
                fig_yr = px.bar(
                    yearly_df,
                    x="Year Label",
                    y="Sales",
                    color="Year Label",
                    color_discrete_sequence=PALETTE,
                    text=yearly_df["Sales"].map(lambda v: fmt_currency(v, 0)),
                    title="Yearly Sales Comparison",
                )
                fig_yr.update_traces(textposition="outside")
                fig_yr.update_layout(xaxis_title="Year", yaxis_title="Sales ($)")
                show_plotly(style_plotly(fig_yr, height=340, show_legend=False))

            with t2:
                fig_season = px.line(
                    season_df,
                    x="Month",
                    y="Avg Monthly Sales",
                    markers=True,
                    title="Average Monthly Seasonality Profile (Jan–Dec)",
                    color_discrete_sequence=["#0D9488"],
                )
                fig_season.update_traces(line=dict(width=3), marker=dict(size=8))
                fig_season.update_layout(yaxis_title="Avg Sales ($)", xaxis_title="")
                show_plotly(style_plotly(fig_season, height=340, show_legend=False))

            fig_wd = px.bar(
                weekday_df,
                x="Day",
                y="Sales",
                color="Orders",
                color_continuous_scale="Indigo" if "Indigo" in px.colors.named_colorscales() else "Blues",
                title="Sales Performance by Day of Week",
                text=weekday_df["Sales"].map(lambda v: fmt_currency(v, 0)),
            )
            fig_wd.update_traces(textposition="outside")
            show_plotly(style_plotly(fig_wd, height=320, show_legend=False))
        else:
            st.info("Date-based trends require a valid Date column.")

    with eda_tabs[1]:
        top_n = st.slider("Number of Top Products to Display", min_value=5, max_value=25, value=10, step=1)
        prod_df = get_product_sales(filtered, top_n=top_n)
        cat_df = get_category_sales(filtered)

        fig_p_bar = px.bar(
            prod_df.sort_values("Sales", ascending=True),
            x="Sales",
            y="Product",
            color="Category",
            orientation="h",
            color_discrete_sequence=PALETTE,
            text=prod_df.sort_values("Sales", ascending=True)["Sales"].map(lambda v: fmt_currency(v, 0)),
            title=f"Top {len(prod_df)} Products by Sales",
        )
        fig_p_bar.update_traces(textposition="outside")
        show_plotly(style_plotly(fig_p_bar, height=max(360, len(prod_df) * 28)))

        c_left, c_right = st.columns(2)
        with c_left:
            fig_cat_bar = px.bar(
                cat_df,
                x="Category",
                y="Sales",
                color="Category",
                color_discrete_sequence=PALETTE,
                text=cat_df["Sales"].map(lambda v: fmt_currency(v, 0)),
                title="Category-wise Sales Comparison",
            )
            fig_cat_bar.update_traces(textposition="outside")
            show_plotly(style_plotly(fig_cat_bar, height=350, show_legend=False))

        with c_right:
            fig_cat_pie = px.pie(
                cat_df,
                values="Sales",
                names="Category",
                hole=0.45,
                color_discrete_sequence=PALETTE,
                title="Category-wise Sales Distribution (%)",
            )
            fig_cat_pie.update_traces(textinfo="percent+label")
            show_plotly(style_plotly(fig_cat_pie, height=350, show_legend=False))

        st.markdown("##### Detailed Product Leaderboard")
        show_cols = [c for c in ["Product", "Category", "Sales", "Profit", "Quantity", "Orders", "Share (%)"] if c in prod_df.columns]
        st.dataframe(prod_df[show_cols], width="stretch", hide_index=True)

    with eda_tabs[2]:
        reg_df = get_region_sales(filtered)
        rc_df = get_region_category_sales(filtered)

        r1, r2 = st.columns(2)
        with r1:
            fig_reg_bar = px.bar(
                reg_df,
                x="Region",
                y="Sales",
                color="Region",
                color_discrete_sequence=PALETTE,
                text=reg_df["Sales"].map(lambda v: fmt_currency(v, 0)),
                title="Region-wise Total Sales",
            )
            fig_reg_bar.update_traces(textposition="outside")
            show_plotly(style_plotly(fig_reg_bar, height=350, show_legend=False))

        with r2:
            fig_reg_pie = px.pie(
                reg_df,
                values="Sales",
                names="Region",
                hole=0.45,
                color_discrete_sequence=PALETTE,
                title="Regional Revenue Share",
            )
            fig_reg_pie.update_traces(textinfo="percent+label")
            show_plotly(style_plotly(fig_reg_pie, height=350, show_legend=False))

        fig_grouped = px.bar(
            rc_df,
            x="Region",
            y="Sales",
            color="Category",
            barmode="group",
            color_discrete_sequence=PALETTE,
            title="Region × Category Sales Breakdown",
        )
        show_plotly(style_plotly(fig_grouped, height=370))

    with eda_tabs[3]:
        st.markdown(
            "Publication-style statistical visualizations generated with **Matplotlib** and **Seaborn**."
        )
        sns.set_theme(style="whitegrid")

        s1, s2 = st.columns(2)
        with s1:
            fig1, ax1 = plt.subplots(figsize=(6.5, 4.2))
            sales_vals = filtered["_sales"].dropna()
            upper_clip = float(np.percentile(sales_vals, 99)) if len(sales_vals) > 10 else float(sales_vals.max())
            sns.histplot(
                sales_vals[sales_vals <= upper_clip],
                bins=30,
                kde=True,
                color="#4F46E5",
                edgecolor="white",
                ax=ax1,
            )
            ax1.set_title("Order Line Sales Distribution (up to 99th percentile)", fontsize=12, fontweight="bold", color="#0F172A")
            ax1.set_xlabel("Sales ($)")
            ax1.set_ylabel("Frequency")
            sns.despine(ax=ax1)
            fig1.tight_layout()
            st.pyplot(fig1)
            plt.close(fig1)

        with s2:
            fig2, ax2 = plt.subplots(figsize=(6.5, 4.2))
            sns.boxplot(
                data=filtered,
                x="_category",
                y="_sales",
                hue="_category",
                palette=PALETTE[: max(1, filtered["_category"].nunique())],
                legend=False,
                showfliers=False,
                ax=ax2,
            )
            ax2.set_title("Sales Spread by Category (Outliers Hidden)", fontsize=12, fontweight="bold", color="#0F172A")
            ax2.set_xlabel("Category")
            ax2.set_ylabel("Sales ($)")
            plt.setp(ax2.get_xticklabels(), rotation=18, ha="right")
            sns.despine(ax=ax2)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)

        s3, s4 = st.columns(2)
        with s3:
            fig3, ax3 = plt.subplots(figsize=(6.5, 4.4))
            pivot = filtered.pivot_table(index="_region", columns="_category", values="_sales", aggfunc="sum", fill_value=0.0)
            sns.heatmap(pivot, annot=True, fmt=",.0f", cmap="YlGnBu", linewidths=0.5, ax=ax3)
            ax3.set_title("Revenue Heatmap: Region × Category ($)", fontsize=12, fontweight="bold", color="#0F172A")
            ax3.set_xlabel("Category")
            ax3.set_ylabel("Region")
            fig3.tight_layout()
            st.pyplot(fig3)
            plt.close(fig3)

        with s4:
            numeric_candidates = filtered.select_dtypes(include=[np.number]).copy()
            # Drop internal helper columns for clean display
            drop_internals = [c for c in numeric_candidates.columns if c.startswith("_")]
            corr_df = numeric_candidates.drop(columns=drop_internals, errors="ignore")
            # Drop constant columns
            corr_df = corr_df.loc[:, corr_df.nunique(dropna=True) > 1]
            fig4, ax4 = plt.subplots(figsize=(6.5, 4.4))
            if corr_df.shape[1] >= 2:
                corr = corr_df.corr()
                sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, linewidths=0.5, ax=ax4)
                ax4.set_title("Numeric Feature Correlation Matrix", fontsize=12, fontweight="bold", color="#0F172A")
            else:
                ax4.text(0.5, 0.5, "Need ≥2 numeric columns for correlation matrix.", ha="center", va="center")
                ax4.axis("off")
            fig4.tight_layout()
            st.pyplot(fig4)
            plt.close(fig4)


# ---------------------------------------------------------------------------
# PAGE 4: MACHINE LEARNING SALES PREDICTION
# ---------------------------------------------------------------------------
elif page == "ML Sales Prediction":
    render_hero(
        "Sales Prediction Using Random Forest Regression",
        "Train an interactive ensemble model with calendar & lag features, evaluate on unseen test data, and forecast future sales.",
        badge="Machine Learning",
    )

    if not has_date:
        st.warning("Time-series sales forecasting requires a valid Date column. Please map a Date column in 'Dataset & Cleaning'.")
        st.stop()

    with st.expander("How does Random Forest Regression work here? (Beginner Guide)", expanded=False):
        st.markdown(
            """
            - **Aggregation:** Transactions are grouped into **Monthly**, **Weekly**, or **Daily** total sales (Monthly typically gives the clearest seasonal signal).
            - **Trend + Seasonality Decomposition:** Decision trees cannot extrapolate upward trends past the training max. To solve this cleanly without leakage, a **deseasonalized linear trend** is fit on the training window only, and **Random Forest Regression** learns the seasonal and short-term fluctuations around that trend.
            - **Feature Engineering:** The forest uses **calendar/seasonality features** (`month`, `quarter`, cyclical sine/cosine signals, `is_q4`, `is_holiday_peak`) plus **detrended lag features** and rolling averages.
            - **Chronological Split:** The oldest rows train the model; the newest rows are held back as an unseen **test set** to avoid data leakage.
            - **Evaluation Metrics:**
              - **R² Score** (closer to `1.0` is better): share of sales variance explained on unseen data.
              - **MAE** (lower is better): average dollar error between actual and predicted sales.
              - **RMSE** (lower is better): penalizes large forecasting misses more heavily.
              - **MAPE** (lower is better): average percentage error.
            - **Future Uncertainty Band:** Individual trees inside the Random Forest vote on each future period, producing a 10th–90th percentile forecast range.
            """
        )

    st.markdown('<div class="section-title">Model Configuration</div>', unsafe_allow_html=True)
    m_c1, m_c2, m_c3, m_c4, m_c5 = st.columns(5)
    with m_c1:
        frequency = st.selectbox("Aggregation", options=["Monthly", "Weekly", "Daily"], index=0)
    with m_c2:
        cfg = FREQ_CONFIG[frequency]
        forecast_periods = st.slider(
            f"Forecast ({cfg['unit_label']})",
            min_value=2,
            max_value=cfg["max_horizon"],
            value=cfg["default_horizon"],
        )
    with m_c3:
        test_ratio_pct = st.slider("Test Split (%)", min_value=15, max_value=35, value=20, step=5)
    with m_c4:
        n_estimators = st.slider("Trees (n_estimators)", min_value=50, max_value=400, value=200, step=50)
    with m_c5:
        max_depth = st.slider("Max Depth", min_value=3, max_value=20, value=10, step=1)

    try:
        with st.spinner("Training Random Forest Regression model..."):
            result = cached_train_forecast(
                std_df=std_df,
                frequency=frequency,
                test_ratio=test_ratio_pct / 100.0,
                n_estimators=n_estimators,
                max_depth=max_depth,
                forecast_periods=forecast_periods,
            )
    except ValueError as err:
        st.error(str(err))
        st.stop()
    except Exception as exc:
        st.error(f"Unexpected modeling error: {exc}")
        st.stop()

    st.session_state["last_model_metrics"] = result.metrics
    st.session_state["last_forecast_df"] = result.future_forecast_df

    # Evaluation Metrics Cards
    st.markdown('<div class="section-title">Model Performance Metrics (Unseen Test Set)</div>', unsafe_allow_html=True)
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        r2_val = result.metrics["r2"]
        r2_note = "Strong fit" if r2_val >= 0.65 else ("Moderate fit" if r2_val >= 0.35 else "Noisy series — try Weekly/Monthly")
        render_kpi_card("R² Score (Test)", f"{r2_val:.3f}", f"{r2_note} • Train R²: {result.metrics['train_r2']:.3f}", "#4F46E5")
    with mc2:
        render_kpi_card("MAE", fmt_currency(result.metrics["mae"], 2), "Mean Absolute Error", "#0D9488")
    with mc3:
        render_kpi_card("RMSE", fmt_currency(result.metrics["rmse"], 2), "Root Mean Squared Error", "#F59E0B")
    with mc4:
        render_kpi_card("MAPE", f"{result.metrics['mape']:.1f}%", f"{result.train_size} train / {result.test_size} test {cfg['unit_label']}", "#0EA5E9")

    # Actual vs Predicted Chart
    st.markdown('<div class="section-title">Actual Sales vs Predicted Sales</div>', unsafe_allow_html=True)
    pred_df = result.predictions_df
    test_start_date = pred_df[pred_df["Split"] == "Test"]["Date"].min()

    fig_avp = go.Figure()
    fig_avp.add_trace(
        go.Scatter(
            x=pred_df["Date"],
            y=pred_df["Actual Sales"],
            mode="lines+markers",
            name="Actual Sales",
            line=dict(color="#0F172A", width=2.5),
            marker=dict(size=5),
            hovertemplate="%{x|%Y-%m-%d}<br>Actual: $%{y:,.2f}<extra></extra>",
        )
    )
    fig_avp.add_trace(
        go.Scatter(
            x=pred_df["Date"],
            y=pred_df["Predicted Sales"],
            mode="lines+markers",
            name="Predicted Sales (RF)",
            line=dict(color="#4F46E5", width=2.3, dash="dash"),
            marker=dict(size=5, symbol="diamond"),
            hovertemplate="%{x|%Y-%m-%d}<br>Predicted: $%{y:,.2f}<extra></extra>",
        )
    )
    if pd.notna(test_start_date):
        fig_avp.add_vline(
            x=pd.Timestamp(test_start_date).timestamp() * 1000,
            line_width=2,
            line_dash="dot",
            line_color="#F43F5E",
            annotation_text="Test Set Starts",
            annotation_position="top left",
        )
    fig_avp.update_layout(title=f"{frequency} Actual vs Predicted Sales (Train & Held-Out Test)", yaxis_title="Sales ($)")
    show_plotly(style_plotly(fig_avp, height=400))

    # Future Forecast Chart with Prediction Band
    st.markdown('<div class="section-title">Future Sales Forecast</div>', unsafe_allow_html=True)
    fc_df = result.future_forecast_df
    hist_tail = result.history_df.tail(min(len(result.history_df), max(24, forecast_periods * 2)))

    fig_fc = go.Figure()
    fig_fc.add_trace(
        go.Scatter(
            x=hist_tail["Date"],
            y=hist_tail["Sales"],
            mode="lines",
            name="Historical Sales",
            line=dict(color="#334155", width=2.3),
            hovertemplate="%{x|%Y-%m-%d}<br>Historical: $%{y:,.2f}<extra></extra>",
        )
    )
    # Uncertainty band (10th to 90th percentile across forest trees)
    fig_fc.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["Date"], fc_df["Date"][::-1]]),
            y=pd.concat([fc_df["Upper Bound"], fc_df["Lower Bound"][::-1]]),
            fill="toself",
            fillcolor="rgba(13, 148, 136, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Forecast Band (10th–90th %)",
        )
    )
    fig_fc.add_trace(
        go.Scatter(
            x=fc_df["Date"],
            y=fc_df["Predicted Sales"],
            mode="lines+markers",
            name="Future Forecast",
            line=dict(color="#0D9488", width=3),
            marker=dict(size=7),
            hovertemplate="%{x|%Y-%m-%d}<br>Forecast: $%{y:,.2f}<extra></extra>",
        )
    )
    fig_fc.update_layout(
        title=f"Projected Sales for the Next {forecast_periods} {cfg['unit_label'].title()}",
        yaxis_title="Sales ($)",
    )
    show_plotly(style_plotly(fig_fc, height=400))

    # Bottom row: Feature Importance + Residual Scatter
    f_col, e_col = st.columns(2)
    with f_col:
        imp_top = result.feature_importance_df.head(12).sort_values("Importance (%)", ascending=True)
        fig_imp = px.bar(
            imp_top,
            x="Importance (%)",
            y="Feature",
            orientation="h",
            color_discrete_sequence=["#4F46E5"],
            text=imp_top["Importance (%)"].map(lambda v: f"{v:.1f}%"),
            title="Top Feature Importances (Random Forest)",
        )
        fig_imp.update_traces(textposition="outside")
        show_plotly(style_plotly(fig_imp, height=360, show_legend=False))

    with e_col:
        test_only = pred_df[pred_df["Split"] == "Test"].copy()
        fig_res = px.scatter(
            test_only,
            x="Actual Sales",
            y="Predicted Sales",
            color_discrete_sequence=["#0EA5E9"],
            title="Test Set: Predicted vs Actual Parity Plot",
        )
        min_v = float(min(test_only["Actual Sales"].min(), test_only["Predicted Sales"].min()))
        max_v = float(max(test_only["Actual Sales"].max(), test_only["Predicted Sales"].max()))
        fig_res.add_trace(
            go.Scatter(
                x=[min_v, max_v],
                y=[min_v, max_v],
                mode="lines",
                name="Ideal Fit (y = x)",
                line=dict(color="#F43F5E", dash="dash"),
            )
        )
        show_plotly(style_plotly(fig_res, height=360))

    # Forecast & Test Tables + Download
    tb1, tb2 = st.tabs(["🔮 Future Forecast Table", "📋 Test Set Predictions"])
    with tb1:
        fc_display = fc_df.copy()
        fc_display["Date"] = pd.to_datetime(fc_display["Date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(fc_display, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download Forecast Results (CSV)",
            data=fc_display.to_csv(index=False).encode("utf-8"),
            file_name=f"retail_sales_forecast_{frequency.lower()}.csv",
            mime="text/csv",
            type="primary",
        )
    with tb2:
        t_display = pred_df[pred_df["Split"] == "Test"].copy()
        t_display["Date"] = pd.to_datetime(t_display["Date"]).dt.strftime("%Y-%m-%d")
        st.dataframe(t_display[["Date", "Actual Sales", "Predicted Sales", "Residual"]], width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5: INSIGHTS & CONCLUSIONS
# ---------------------------------------------------------------------------
elif page == "Insights & Conclusions":
    render_hero(
        "Business Insights, Conclusions & Methodology",
        "Dynamic, data-backed recommendations generated directly from the active retail dataset and ML forecasting model.",
        badge="Executive Conclusions",
    )

    model_metrics = st.session_state.get("last_model_metrics")
    forecast_df = st.session_state.get("last_forecast_df")

    if model_metrics is None and has_date:
        try:
            n_months = int(std_df["_year_month"].nunique())
            default_freq = "Monthly" if n_months >= 14 else "Weekly"
            quick_res = cached_train_forecast(std_df, default_freq, 0.2, 200, 10, 6 if default_freq == "Monthly" else 8)
            model_metrics = quick_res.metrics
            forecast_df = quick_res.future_forecast_df
        except Exception:
            pass

    insights = generate_business_insights(std_df, kpis_all, model_metrics=model_metrics, forecast_df=forecast_df)

    st.markdown('<div class="section-title">Data-Driven Business Insights & Action Plan</div>', unsafe_allow_html=True)
    for idx, ins in enumerate(insights):
        accent = PALETTE[idx % len(PALETTE)]
        st.markdown(
            f"""
            <div class="insight-card" style="--accent: {accent};">
                <div class="insight-cat">{ins['category']}</div>
                <div class="insight-title">{ins['title']}</div>
                <div class="insight-detail">{ins['detail']}</div>
                <div class="insight-action"><strong>Recommended Action:</strong> {ins['action']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Project Conclusions & Technical Summary</div>', unsafe_allow_html=True)
    con1, con2 = st.columns(2)
    with con1:
        st.markdown(
            """
            **Key Takeaways**
            - **End-to-End Pipeline:** Raw retail CSV data is validated, cleaned (missing values & duplicates handled), mapped to standard fields, analyzed, visualized, and fed into a forecasting model.
            - **Dynamic Analytics:** Every KPI, chart, table, and conclusion recomputes live from the uploaded dataset — zero hardcoded numbers.
            - **Multi-Library Visualization:** Combines interactive **Plotly** dashboards with publication-style **Matplotlib** and **Seaborn** statistical charts.
            """
        )
    with con2:
        st.markdown(
            """
            **Machine Learning Conclusion**
            - **Algorithm:** Random Forest Regression (`scikit-learn`) captures non-linear seasonality and short-term sales momentum via calendar and lag features.
            - **Validation Rigor:** Uses a chronological train/test split to reflect real-world forecasting without future data leakage.
            - **Future Enhancements:** Add external features (holidays, ad spend, weather), compare against XGBoost / Prophet, and support store-level SKU forecasting.
            """
        )

    # Export Summary Report
    report_lines = [
        "RETAIL SALES ANALYSIS AND PREDICTION - SUMMARY REPORT",
        "=" * 55,
        f"Active Dataset: {dataset_name}",
        f"Records Analyzed: {cleaning_report['rows_after']:,}",
        f"Total Revenue: ${kpis_all['total_sales']:,.2f}",
        f"Total Orders: {kpis_all['total_orders']:,}",
        f"Average Order Value: ${kpis_all['avg_order_value']:,.2f}",
        f"Best-Selling Product: {kpis_all['best_product']} (${kpis_all['best_product_sales']:,.2f})",
        f"Top Category: {kpis_all['top_category']} (${kpis_all['top_category_sales']:,.2f})",
        f"Top Region: {kpis_all['top_region']} (${kpis_all['top_region_sales']:,.2f})",
        "",
        "KEY INSIGHTS & RECOMMENDATIONS",
        "-" * 55,
    ]
    for i, ins in enumerate(insights, 1):
        report_lines.append(f"{i}. [{ins['category']}] {ins['title']}")
        report_lines.append(f"   Detail: {ins['detail']}")
        report_lines.append(f"   Action: {ins['action']}\n")

    st.download_button(
        "⬇️ Download Executive Summary Report (.txt)",
        data="\n".join(report_lines).encode("utf-8"),
        file_name="retail_sales_insights_report.txt",
        mime="text/plain",
    )
