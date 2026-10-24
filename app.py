"""
WTMC2021 Network Intrusion Detection Dashboard
===============================================
Streamlit app for visualising saved model metrics and classifying
network flows from uploaded CSV files.

Run:  streamlit run app.py
"""

import json
import os
import tempfile
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from helpers import validate_ea_ids_input
from ea_ids_pipeline import EAIDSPipeline, resolve_rf_model_path
from ea_ids_feature_adapter import load_canonical_feature_names
from replay_pcap_ea_ids import extract_raw_flows
from live_capture_manager import LiveCaptureManager, CaptureState

# ════════════════════════════════════════════════════════════
# Page configuration
# ════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="WTMC2021 · Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════
# Custom CSS — dark cybersecurity enhancements
# ════════════════════════════════════════════════════════════

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,100..700,0..1,-50..200');

/* ── Global ─────────────────────────────────── */
html, body, p, div, label, input, button, select, textarea {
    font-family: 'Inter', sans-serif;
}

/* Ensure Material Symbols and Streamlit icon ligatures are NEVER overridden by Inter */
[data-testid*="Icon"],
[data-testid*="Icon"] *,
[class*="material-symbols"],
.material-symbols-rounded,
.material-icons,
[data-testid="stExpanderToggleIcon"],
[data-testid="stExpanderToggleIcon"] * {
    font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
    font-style: normal !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap !important;
    word-wrap: normal !important;
    direction: ltr !important;
    -webkit-font-feature-settings: 'liga' 1 !important;
    font-feature-settings: 'liga' 1 !important;
}

/* ── Expanders Layout Safeguard ──────────────── */
details[data-testid="stExpander"] summary {
    display: flex !important;
    align-items: center !important;
    gap: 10px !important;
    padding: 10px 14px !important;
}

details[data-testid="stExpander"] summary [data-testid="stExpanderToggleIcon"] {
    flex-shrink: 0 !important;
    min-width: 24px !important;
    width: 24px !important;
    overflow: hidden !important;
}

details[data-testid="stExpander"] summary p,
details[data-testid="stExpander"] summary span:not([data-testid="stExpanderToggleIcon"]) {
    overflow: visible !important;
    white-space: normal !important;
}

.stApp {
    background: linear-gradient(160deg, #070b14 0%, #0d1225 40%, #0a0f1e 100%);
}

/* ── Sidebar ────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: rgba(8, 12, 24, 0.96);
    border-right: 1px solid rgba(0, 212, 255, 0.10);
}
section[data-testid="stSidebar"] .stRadio label {
    font-weight: 500;
}

/* ── Metric cards ───────────────────────────── */
div[data-testid="stMetric"] {
    background: rgba(14, 20, 38, 0.80);
    border: 1px solid rgba(0, 212, 255, 0.12);
    border-radius: 12px;
    padding: 12px 14px !important;
    box-shadow: 0 0 20px rgba(0, 212, 255, 0.06);
    transition: border-color 0.3s, box-shadow 0.3s;
    min-width: 0 !important;
}
div[data-testid="stMetric"]:hover {
    border-color: rgba(0, 212, 255, 0.30);
    box-shadow: 0 0 28px rgba(0, 212, 255, 0.12);
}
div[data-testid="stMetric"] label,
div[data-testid="stMetric"] [data-testid="stMetricLabel"],
div[data-testid="stMetric"] [data-testid="stMetricLabel"] > div,
div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {
    color: #8da2c0 !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    white-space: normal !important;
    line-height: 1.25 !important;
    overflow: visible !important;
    text-overflow: clip !important;
    word-break: normal !important;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"],
div[data-testid="stMetric"] [data-testid="stMetricValue"] > div {
    color: #00d4ff !important;
    font-size: clamp(1.15rem, 1.35vw, 1.35rem) !important;
    font-weight: 700 !important;
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: clip !important;
    line-height: 1.3 !important;
}

/* Compact text sizing specifically for long textual metrics like Flow ID and Completion Time */
.compact-metric div[data-testid="stMetric"] [data-testid="stMetricValue"],
.compact-metric div[data-testid="stMetric"] [data-testid="stMetricValue"] > div {
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    white-space: nowrap !important;
    overflow: hidden !important;
    text-overflow: ellipsis !important;
    line-height: 1.35 !important;
}
div[data-testid="stMetric"] [data-testid="stMetricDelta"],
div[data-testid="stMetric"] [data-testid="stMetricDelta"] > div {
    font-size: 0.78rem !important;
    overflow: visible !important;
    text-overflow: clip !important;
    white-space: normal !important;
}

/* ── Headings ───────────────────────────────── */
h1, h2, h3 { color: #e8ecf1; }
h1 { letter-spacing: -0.02em; }

/* ── DataFrames ─────────────────────────────── */
div[data-testid="stDataFrame"] {
    border: 1px solid rgba(0, 212, 255, 0.10);
    border-radius: 10px;
    overflow: hidden;
}

/* ── Buttons ────────────────────────────────── */
.stDownloadButton button {
    background: linear-gradient(135deg, #00b4d8, #00d4ff) !important;
    color: #0a0e1a !important;
    font-weight: 600;
    border: none !important;
    border-radius: 8px;
    transition: transform 0.15s, box-shadow 0.15s;
}
.stDownloadButton button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 20px rgba(0, 212, 255, 0.30);
}

/* ── File uploader ──────────────────────────── */
div[data-testid="stFileUploader"] {
    border: 2px dashed rgba(0, 212, 255, 0.20);
    border-radius: 12px;
    padding: 10px;
    transition: border-color 0.3s;
}
div[data-testid="stFileUploader"]:hover {
    border-color: rgba(0, 212, 255, 0.40);
}

/* ── Tabs ───────────────────────────────────── */
button[data-baseweb="tab"] {
    font-weight: 600 !important;
    letter-spacing: 0.02em;
}

/* ── Info / Warning banners ─────────────────── */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* ── Divider ────────────────────────────────── */
hr {
    border-color: rgba(0, 212, 255, 0.08) !important;
}
</style>
""",
    unsafe_allow_html=True,
)

# ════════════════════════════════════════════════════════════
# Constants
# ════════════════════════════════════════════════════════════

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "rf_model_bundle.joblib")
REPORT_PATH = os.path.join(BASE_DIR, "rf_per_class_report.csv")
CM_PATH = os.path.join(BASE_DIR, "rf_confusion_matrix.csv")

# EA-IDS Canonical 79-Feature / 25-Class Benchmark Paths
EA_IDS_METRICS_PATH = os.path.join(BASE_DIR, "captures", "evaluation", "ea_ids_five_model_metrics.csv")
EA_IDS_PER_CLASS_PATH = os.path.join(BASE_DIR, "captures", "evaluation", "ea_ids_per_class_comparison.csv")
EA_IDS_CONFUSION_PATH = os.path.join(BASE_DIR, "captures", "evaluation", "ea_ids_confusion_matrices.json")
EA_IDS_BENCHMARK_META = os.path.join(BASE_DIR, "captures", "evaluation", "reconstructed_benchmark_metadata.json")

# Milestone C Energy & Carbon Benchmark Paths
ENERGY_SUMMARY_PATH = os.path.join(BASE_DIR, "captures", "evaluation", "energy_carbon_benchmark_summary.csv")
ENERGY_RAW_PATH = os.path.join(BASE_DIR, "captures", "evaluation", "energy_carbon_benchmark_raw.json")
METHODOLOGY_REPORT_PATH = os.path.join(BASE_DIR, "captures", "evaluation", "methodology_report.md")

# Colour palette
CYAN = "#00d4ff"
GREEN = "#00ff88"
AMBER = "#ffaa00"
RED = "#ff4757"
LIGHT_CYAN = "#7dd8f0"
TEXT_DIM = "#7a8ba8"

# ════════════════════════════════════════════════════════════
# Canonical EA-IDS Metadata & Feature Schemas
# ════════════════════════════════════════════════════════════


@st.cache_resource
def _load_ea_ids_metadata():
    """Load canonical 79 features and 25 class labels."""
    encoder_path = os.path.join(BASE_DIR, "models", "ea_ids", "ea_ids_label_encoder.joblib")
    if os.path.exists(encoder_path):
        le = joblib.load(encoder_path)
        ea_classes = list(le.classes_)
    else:
        ea_classes = []
    ea_features = load_canonical_feature_names()
    return ea_features, ea_classes


features, classes = _load_ea_ids_metadata()




# ════════════════════════════════════════════════════════════
# Plotly helper
# ════════════════════════════════════════════════════════════


def _apply_dark_layout(fig, title="", height=520):
    """Apply the dashboard dark theme to a Plotly figure."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#c8d0dc"), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#a0aab8", size=11),
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)", font_color="#a0aab8"),
    )
    fig.update_xaxes(
        gridcolor="rgba(255,255,255,0.04)",
        zeroline=False,
        tickfont=dict(size=10),
    )
    fig.update_yaxes(
        gridcolor="rgba(255,255,255,0.04)",
        zeroline=False,
        tickfont=dict(size=10),
    )
    return fig


# ════════════════════════════════════════════════════════════
# EA-IDS Pipeline Resource Caching (Lazy Loaded)
# ════════════════════════════════════════════════════════════


@st.cache_resource(show_spinner="Loading EA-IDS Random Forest model...")
def _load_cached_ea_ids_rf():
    """Lazily load the large Random Forest model once and cache across modes."""
    rf_path = resolve_rf_model_path(project_root=BASE_DIR)
    if rf_path is None or not rf_path.exists():
        raise FileNotFoundError(
            "random_forest_baseline.joblib was not found in models/ea_ids/."
        )
    return joblib.load(rf_path)


@st.cache_resource(show_spinner="Loading EA-IDS pipeline...")
def _get_ea_ids_pipeline(mode: str, threshold: int = 3):
    """Instantiate and cache the EA-IDS pipeline, reusing cached RF model if needed."""
    rf_model = None
    if mode in {"cascade", "rf"}:
        rf_model = _load_cached_ea_ids_rf()
    return EAIDSPipeline(
        project_root=BASE_DIR,
        mode=mode,
        leaf_support_threshold=threshold,
        rf_model=rf_model,
    )


# ════════════════════════════════════════════════════════════
# Sidebar navigation
# ════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("# 🛡️ WTMC2021")
    st.caption("Network Intrusion Detection System")
    st.divider()
    page = st.radio(
        "Navigate",
        [
            "🏠 Overview",
            "📊 Per-Class Evaluation",
            "⚡ EA-IDS Traffic Detection",
            "⚡ Energy & Resource Benchmarks",
            "📡 Live Monitoring (Prototype)",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        f"<small style='color:{TEXT_DIM}'>"
        "**Active Pipeline** Canonical EA-IDS (79 features · 25 classes)<br>"
        "**Inference Modes** 5 Models (DT · RF · Cascade · DNNs)<br>"
        "**Cascade Threshold** Validation-optimal τ=3<br>"
        "**Benchmark** CICIDS2017 Stratified Reconstructed Split"
        "</small>",
        unsafe_allow_html=True,
    )

# ════════════════════════════════════════════════════════════
#  PAGE — Overview
# ════════════════════════════════════════════════════════════

         
if page == "🏠 Overview":
    st.markdown("## 🛡️ Network Intrusion Detection Dashboard")
    st.markdown(
        "**Canonical EA-IDS Architecture** · Reconstructed High-Efficiency Pipeline (79 Features · 25 Classes)"
    )
    st.divider()

    # ────────────────────────────────────────────────────────────
    #  SECTION 1: EA-IDS Reconstructed Benchmark Performance
    # ────────────────────────────────────────────────────────────
    st.markdown("### ⚡ EA-IDS Pipeline Performance (Reconstructed Benchmark · 79 Features · 25 Classes)")
    st.info(
        "**Reconstructed Benchmark Results** (reconstructed offline benchmark, not live network traffic). "
        "Evaluated on **N = 314,651 held-out test flows** from a reproducible 70/15/15 stratified split. "
        "All five modes operate on the **canonical 79-feature schema** predicting across **25 traffic classes**.",
        icon="⚡",
    )

    ea_metrics_path = os.path.join(BASE_DIR, "captures", "evaluation", "ea_ids_five_model_metrics.csv")
    if os.path.exists(ea_metrics_path):
        ea_df = pd.read_csv(ea_metrics_path)

        # 5 Model Metric Cards
        ea_cols = st.columns(5)
        for col, (_, row) in zip(ea_cols, ea_df.iterrows()):
            with col:
                st.markdown(f"#### {row['model']}")
                st.metric("Test Accuracy", f"{row['accuracy']:.2%}")
                st.metric("Macro F1", f"{row['macro_f1']:.4f}")
                st.metric("Weighted F1", f"{row['weighted_f1']:.4f}")
                st.metric("Throughput (flows/s)", f"{row['full_test_throughput_flows_sec']:,.0f}")
                st.caption(f"Warm Latency: {row['single_flow_warm_latency_ms']:.3f} ms")

        st.markdown("#### 📊 Comparative Benchmark Matrix (79 Features · 25 Output Classes)")
        display_ea = ea_df[[
            "model", "test_samples", "accuracy", "macro_f1", "weighted_f1",
            "full_test_throughput_flows_sec", "single_flow_warm_latency_ms"
        ]].copy()
        display_ea.columns = [
            "Model Mode", "Test Samples", "Accuracy", "Macro F1", "Weighted F1",
            "Throughput (flows/s)", "Warm Latency (ms)"
        ]
        display_ea["Accuracy"] = display_ea["Accuracy"].apply(lambda v: f"{v:.4%}")
        display_ea["Macro F1"] = display_ea["Macro F1"].apply(lambda v: f"{v:.4f}")
        display_ea["Weighted F1"] = display_ea["Weighted F1"].apply(lambda v: f"{v:.4f}")
        display_ea["Throughput (flows/s)"] = display_ea["Throughput (flows/s)"].apply(lambda v: f"{v:,.0f}")
        display_ea["Warm Latency (ms)"] = display_ea["Warm Latency (ms)"].apply(lambda v: f"{v:.3f} ms")
        display_ea["Input Features"] = "79 canonical features"
        display_ea["Output Classes"] = "25 classes"
        st.dataframe(display_ea, use_container_width=True, hide_index=True)

        st.caption(
            "Cascade threshold T=3 selected via validation set grid search. "
            "Timing protocol measures pure inference separately from model loading and feature imputation/scaling."
        )
    else:
        st.warning("EA-IDS metrics file not found at `captures/evaluation/ea_ids_five_model_metrics.csv`.")

    # ────────────────────────────────────────────────────────────
    #  SECTION 2: Supported Attack Labels & Canonical Features
    # ────────────────────────────────────────────────────────────
    st.divider()
    st.markdown("### 🏷️ Supported Attack Labels & Canonical Feature Schema")

    tab_labels, tab_ea_feats = st.tabs([
        "🏷️ Canonical Attack Classes (25)", "⚡ Canonical Features (79)"
    ])

    with tab_labels:
        st.markdown("##### EA-IDS Canonical Traffic Classes (25 Classes)")
        st.caption("Target classes predicted by all 5 active EA-IDS pipeline modes:")
        st.dataframe(
            pd.DataFrame({"#": range(1, len(classes) + 1), "EA-IDS Class": classes}),
            use_container_width=True,
            hide_index=True,
        )

    with tab_ea_feats:
        st.markdown("##### EA-IDS Canonical Features (79 Features)")
        st.caption("Complete canonical CICIDS2017 feature set used by all 5 EA-IDS pipeline modes:")
        ea_feat_df = pd.DataFrame({
            "#": range(1, len(features) + 1),
            "Canonical Feature name": features,
        })
        st.dataframe(ea_feat_df, use_container_width=True, hide_index=True)




# ════════════════════════════════════════════════════════════
#  PAGE — Per-Class Evaluation
# ════════════════════════════════════════════════════════════

elif page == "📊 Per-Class Evaluation":
    st.markdown("## 📊 Per-Class Evaluation")
    st.info(
        "Metrics below were computed on the **held-out test set** (N = 314,651 flows, 70/15/15 stratified split). "
        "All five EA-IDS pipeline modes evaluate against the canonical 79-feature schema across **25 traffic classes**.",
        icon="⚡",
    )

    if os.path.exists(EA_IDS_PER_CLASS_PATH) and os.path.exists(EA_IDS_CONFUSION_PATH):
        import json

        per_class_df = pd.read_csv(EA_IDS_PER_CLASS_PATH)
        with open(EA_IDS_CONFUSION_PATH, "r") as f:
            all_cms = json.load(f)

        model_options = [
            "Decision Tree",
            "DT + RF Cascade (T=3)",
            "Random Forest",
            "Original DNN",
            "Class-Weighted DNN",
        ]

        col_sel, col_mode_summary = st.columns([1.1, 3.9])
        with col_sel:
            selected_eval_model = st.selectbox(
                "Select Model Architecture",
                model_options,
                help="Inspect precision, recall, F1, and confusion matrices for any of the 5 EA-IDS models.",
            )

        p_col = f"{selected_eval_model}_precision"
        r_col = f"{selected_eval_model}_recall"
        f1_col = f"{selected_eval_model}_f1"

        macro_f1 = per_class_df[f1_col].mean()
        weighted_f1 = (
            (per_class_df[f1_col] * per_class_df["support"]).sum()
            / per_class_df["support"].sum()
        )
        avg_precision = per_class_df[p_col].mean()
        avg_recall = per_class_df[r_col].mean()

        with col_mode_summary:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Macro F1", f"{macro_f1:.4f}")
            m2.metric("Weighted F1", f"{weighted_f1:.4f}")
            m3.metric("Macro Precision", f"{avg_precision:.4f}")
            m4.metric("Macro Recall", f"{avg_recall:.4f}")

        st.divider()

        tab_metrics, tab_cm = st.tabs(
            ["🎯 Precision / Recall / F1", "🗺️ Confusion Matrix"]
        )

        # ── Tab 1: Per-class metrics ────────────────────────────
        with tab_metrics:
            # ── Interactive F1 bar chart ───────────────────────
            st.markdown(f"#### F1 Score by Class — {selected_eval_model}")
            chart_df = per_class_df[["class", f1_col]].copy()
            chart_df = chart_df.rename(columns={f1_col: "f1-score", "class": "Class"})
            chart_df = chart_df.sort_values("f1-score", ascending=True)
            chart_df["colour"] = chart_df["f1-score"].apply(
                lambda v: GREEN if v >= 0.90 else (AMBER if v >= 0.60 else RED)
            )

            fig_f1 = go.Figure(
                go.Bar(
                    y=chart_df["Class"],
                    x=chart_df["f1-score"],
                    orientation="h",
                    marker_color=chart_df["colour"],
                    hovertemplate="%{y}<br>F1: %{x:.4f}<extra></extra>",
                )
            )
            _apply_dark_layout(
                fig_f1,
                title=f"F1 Score per Class (N = 314,651 held-out test flows) — {selected_eval_model}",
                height=max(420, len(chart_df) * 26),
            )
            fig_f1.update_xaxes(range=[0, 1.05], title_text="F1 Score")
            st.plotly_chart(fig_f1, use_container_width=True)

            # ── Grouped precision / recall / F1 ────────────
            st.markdown(f"#### Precision · Recall · F1 Comparison — {selected_eval_model}")
            melt_df = per_class_df[["class", p_col, r_col, f1_col]].copy()
            melt_df = melt_df.rename(columns={
                "class": "Class",
                p_col: "precision",
                r_col: "recall",
                f1_col: "f1-score",
            })
            melted = melt_df.melt(
                id_vars="Class", var_name="Metric", value_name="Score"
            )
            colour_map = {
                "precision": CYAN,
                "recall": LIGHT_CYAN,
                "f1-score": GREEN,
            }
            fig_comp = px.bar(
                melted,
                x="Score",
                y="Class",
                color="Metric",
                orientation="h",
                barmode="group",
                color_discrete_map=colour_map,
            )
            _apply_dark_layout(
                fig_comp,
                title=f"Precision / Recall / F1 Comparison — {selected_eval_model}",
                height=max(500, len(per_class_df) * 30),
            )
            fig_comp.update_xaxes(range=[0, 1.05])
            st.plotly_chart(fig_comp, use_container_width=True)

            # ── Data table ──────────────────────────────────
            st.markdown(f"#### Full Classification Report ({selected_eval_model})")
            display_report = pd.DataFrame({
                "Class": per_class_df["class"],
                "Support": per_class_df["support"].apply(lambda v: f"{int(v):,}"),
                "Precision": per_class_df[p_col].apply(lambda v: f"{v:.4f}"),
                "Recall": per_class_df[r_col].apply(lambda v: f"{v:.4f}"),
                "F1-Score": per_class_df[f1_col].apply(lambda v: f"{v:.4f}"),
            })
            st.dataframe(display_report, use_container_width=True, hide_index=True)

            with st.expander("📋 View All Five EA-IDS Models F1 Score Comparison Matrix"):
                all_f1_df = pd.DataFrame({"Class": per_class_df["class"], "Support": per_class_df["support"]})
                for m in model_options:
                    all_f1_df[m] = per_class_df[f"{m}_f1"].apply(lambda v: f"{v:.4f}")
                st.dataframe(all_f1_df, use_container_width=True, hide_index=True)

        # ── Tab 2: Confusion matrix ─────────────────────────────
        with tab_cm:
            if selected_eval_model in all_cms:
                cm_matrix = np.array(all_cms[selected_eval_model])
                labels = per_class_df["class"].tolist()

                view = st.radio(
                    "View Mode",
                    ["Raw counts (log scale)", "Normalised (%)"],
                    horizontal=True,
                    key="eval_cm_view",
                )

                if view.startswith("Raw"):
                    z_vals = np.log1p(cm_matrix).tolist()
                    hover_vals = cm_matrix.tolist()
                    cbar_title = "log₁₀(count+1)"
                else:
                    row_sums = cm_matrix.sum(axis=1, keepdims=True)
                    row_sums = np.where(row_sums == 0, 1, row_sums)
                    normed = (cm_matrix / row_sums * 100)
                    z_vals = normed.tolist()
                    hover_vals = normed.tolist()
                    cbar_title = "% of true class"

                fig_cm = go.Figure(
                    go.Heatmap(
                        z=z_vals,
                        x=labels,
                        y=labels,
                        customdata=hover_vals,
                        colorscale=[
                            [0.0, "#070b14"],
                            [0.2, "#0b1e3d"],
                            [0.4, "#0c4a7a"],
                            [0.6, "#0098c7"],
                            [0.8, "#00d4ff"],
                            [1.0, "#a0f0ff"],
                        ],
                        hovertemplate=(
                            "True: %{y}<br>Predicted: %{x}<br>"
                            "Value: %{customdata:.2f}<extra></extra>"
                        ),
                        colorbar=dict(
                            title=dict(text=cbar_title, font=dict(color="#a0aab8")),
                            tickfont=dict(color="#a0aab8"),
                        ),
                    )
                )
                _apply_dark_layout(
                    fig_cm,
                    title=f"Confusion Matrix (N = 314,651 held-out test flows) — {selected_eval_model}",
                    height=max(620, len(labels) * 28),
                )
                fig_cm.update_xaxes(
                    title_text="Predicted label",
                    tickangle=-45,
                    tickfont=dict(size=9),
                )
                fig_cm.update_yaxes(
                    title_text="True label",
                    tickfont=dict(size=9),
                    autorange="reversed",
                )
                st.plotly_chart(fig_cm, use_container_width=True)

                # ── Raw table (expandable) ──────────────────────
                with st.expander(f"View raw confusion matrix table ({selected_eval_model})"):
                    cm_df = pd.DataFrame(cm_matrix, index=labels, columns=labels)
                    st.dataframe(cm_df, use_container_width=True)
            else:
                st.warning(f"Confusion matrix for '{selected_eval_model}' not found in `ea_ids_confusion_matrices.json`.")
    else:
        st.warning(
            "EA-IDS evaluation artifacts not found. "
            "Ensure `ea_ids_per_class_comparison.csv` and `ea_ids_confusion_matrices.json` are in `captures/evaluation/`."
        )





# ════════════════════════════════════════════════════════════
#  PAGE — EA-IDS Traffic Detection
# ════════════════════════════════════════════════════════════

elif page == "⚡ EA-IDS Traffic Detection":

    def ea_ids_traffic_detection_page():
        st.markdown("## ⚡ EA-IDS Traffic Detection")
        st.markdown(
            f"<p style='color:{TEXT_DIM}'>"
            "Energy-Aware Network Intrusion Detection System · High-Efficiency Multi-Model Inference (79 Canonical Features)"
            "</p>",
            unsafe_allow_html=True,
        )
        st.divider()

        # Architecture & Feature Schema Note
        st.info(
            "ℹ️ **Architecture & Feature Schema Note:**\n\n"
            "• **79 Canonical Features:** All five modes use the complete 79-feature CICIDS2017 schema with verified median imputation and label encoding (25 traffic classes).\n\n"
            "• **Decision Tree (Efficiency Baseline):** Ultra-fast, microsecond per-flow inference — throughput >3.8M flows/sec on test data.\n\n"
            "• **Random Forest (Standalone):** Highest Macro-F1 (0.9638) — ~389 MiB artifact, loaded lazily only when selected.\n\n"
            "• **DT + RF Cascade (Adaptive Routing):** Routes low-confidence tree leaf nodes (support ≤ τ) to Random Forest. Validated optimal threshold τ=3 (val Macro-F1 0.9648). Achieves DT-class throughput with RF-class accuracy.\n\n"
            "• **Original DNN / Class-Weighted DNN:** Keras models trained on 79 features with StandardScaler pre-processing (25 output classes). Scaling is applied automatically inside the EA-IDS pipeline for DNN modes."
        )

        # Model Selection & Cascade Threshold
        col_model, col_thresh = st.columns([3, 2])
        with col_model:
            model_choice = st.selectbox(
                "Model Architecture",
                [
                    "Decision Tree (Efficiency Baseline)",
                    "DT + RF Cascade (Adaptive Routing)",
                    "Random Forest (Standalone)",
                    "Original DNN",
                    "Class-weighted DNN",
                ],
                help="Select the model architecture. Random Forest is loaded lazily into memory only when selected or required by cascade routing. DNNs use scaled features and TensorFlow/Keras.",
            )
        mode_map = {
            "Decision Tree (Efficiency Baseline)": "tree",
            "DT + RF Cascade (Adaptive Routing)": "cascade",
            "Random Forest (Standalone)": "rf",
            "Original DNN": "dnn",
            "Class-weighted DNN": "dnn_weighted",
        }
        selected_mode = mode_map[model_choice]

        with col_thresh:
            if selected_mode == "cascade":
                cascade_threshold = st.slider(
                    "Leaf Support Threshold (τ)",
                    min_value=1,
                    max_value=100,
                    value=3,
                    step=1,
                    help="Flows reaching decision tree leaf nodes with sample support ≤ τ are routed to Random Forest. Validation-optimal: τ=3 (best val Macro-F1 on N=314,651 held-out flows).",
                )
            else:
                cascade_threshold = 3
                st.markdown(
                    f"<div style='padding-top:28px; color:{TEXT_DIM}; font-size:13px;'>"
                    "<em>Leaf support threshold is active only in Cascade mode</em>"
                    "</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("### 📥 Ingest Traffic Capture or Flows")

        tab_upload, tab_sample = st.tabs(["📁 Upload PCAP / CSV", "🧪 Sample PCAP Replay"])

        new_raw_df = None
        new_source_desc = None

        with tab_upload:
            uploaded_file = st.file_uploader(
                "Upload Traffic Capture (PCAP/PCAPNG) or Pre-extracted Flow CSV",
                type=["csv", "pcap", "pcapng"],
                key="ea_ids_uploader",
                help="Upload raw PCAP/PCAPNG captures (extracted via Scapy & CICFlowMeter) or CSV files containing the 79 EA-IDS / CICFlowMeter features.",
            )
            if uploaded_file is not None:
                ext = os.path.splitext(uploaded_file.name)[1].lower()
                if ext in [".pcap", ".pcapng"]:
                    with st.spinner("Extracting bidirectional IP flows using Scapy & CICFlowMeter..."):
                        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                            tf.write(uploaded_file.getbuffer())
                            temp_pcap_path = tf.name
                        try:
                            new_raw_df = extract_raw_flows(temp_pcap_path, project_root=BASE_DIR)
                            new_source_desc = f"Uploaded PCAP: {uploaded_file.name} ({len(new_raw_df)} flows extracted)"
                        except Exception as exc:
                            st.error(f"❌ PCAP flow extraction failed: {exc}")
                            new_raw_df = None
                        finally:
                            try:
                                os.remove(temp_pcap_path)
                            except OSError:
                                pass
                elif ext == ".csv":
                    try:
                        new_raw_df = pd.read_csv(uploaded_file)
                        new_source_desc = f"Uploaded CSV: {uploaded_file.name} ({len(new_raw_df)} rows)"
                    except Exception as exc:
                        st.error(f"❌ Failed to parse CSV: {exc}")
                        new_raw_df = None

        with tab_sample:
            st.markdown(
                "Replay the verified test capture `captures/test_pcap/initial_test.pcap` "
                "directly through the EA-IDS flow extraction and multi-model pipeline."
            )
            sample_pcap = os.path.join(BASE_DIR, "captures", "test_pcap", "initial_test.pcap")
            if os.path.exists(sample_pcap):
                if st.button("▶️ Run Sample PCAP Replay (initial_test.pcap)", type="primary"):
                    with st.spinner("Extracting flows and replaying initial_test.pcap..."):
                        try:
                            new_raw_df = extract_raw_flows(sample_pcap, project_root=BASE_DIR)
                            new_source_desc = f"Sample PCAP Replay: initial_test.pcap ({len(new_raw_df)} flows)"
                        except Exception as exc:
                            st.error(f"❌ Sample replay extraction failed: {exc}")
                            new_raw_df = None
            else:
                st.warning("Sample capture file `captures/test_pcap/initial_test.pcap` not found on disk.")

        if new_raw_df is not None:
            st.session_state["ea_ids_raw_df"] = new_raw_df
            st.session_state["ea_ids_source_desc"] = new_source_desc

        raw_df = st.session_state.get("ea_ids_raw_df")
        source_desc = st.session_state.get("ea_ids_source_desc")

        if raw_df is None:
            st.info("👆 Upload a `.pcap`, `.pcapng`, or `.csv` file, or run the sample replay above to begin detection.")
            return

        col_btn_reset, _ = st.columns([1, 5])
        with col_btn_reset:
            if st.button("🔄 Clear Ingested Data"):
                st.session_state.pop("ea_ids_raw_df", None)
                st.session_state.pop("ea_ids_source_desc", None)
                st.rerun()

        features_df, metadata_df, errors, warnings = validate_ea_ids_input(raw_df)

        if errors:
            for err in errors:
                st.error(f"❌ **Input Validation Error:** {err}")
            with st.expander("📋 View Expected 79 Canonical Features (EA-IDS / CICIDS2017)"):
                canonical_cols = load_canonical_feature_names()
                st.dataframe(
                    pd.DataFrame({
                        "Feature Index": range(1, len(canonical_cols) + 1),
                        "Canonical Feature Name": canonical_cols,
                    }),
                    use_container_width=True,
                    hide_index=True,
                )
            return

        if warnings:
            for warn in warnings:
                st.warning(f"⚠️ **Data Notice:** {warn}")

        # Load Pipeline
        try:
            pipeline = _get_ea_ids_pipeline(selected_mode, cascade_threshold)
        except Exception as exc:
            st.error(f"❌ **Failed to load EA-IDS model:** {exc}")
            return

        # Execute Prediction
        with st.spinner(f"Running inference with {model_choice}..."):
            preds = pipeline.predict(features_df)

        # Prediction Summary Cards
        st.success(f"✅ Classified {len(preds):,} flows from **{source_desc}** using **{model_choice}**.")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Flows", f"{len(preds):,}")
        m2.metric("Batch Duration", f"{preds['batch_inference_seconds'].iloc[0]:.4f} s")
        m3.metric("Per-Flow Latency", f"{preds['per_flow_latency_ms'].iloc[0]:.3f} ms")
        unique_classes = preds["predicted_label"].nunique()
        m4.metric("Classes Detected", f"{unique_classes}")

        if selected_mode == "cascade":
            routed_count = int(preds["routed_to_random_forest"].sum())
            pct_routed = (routed_count / len(preds)) * 100.0 if len(preds) > 0 else 0.0
            cm1, cm2, cm3, cm4 = st.columns(4)
            cm1.metric("Flows Routed to RF", f"{routed_count} ({pct_routed:.1f}%)")
            cm2.metric("Min Leaf Support", f"{preds['leaf_support'].min()}")
            cm3.metric("Median Leaf Support", f"{preds['leaf_support'].median():.0f}")
            cm4.metric("Max Leaf Support", f"{preds['leaf_support'].max()}")

        # Class Distribution Bar Chart
        st.markdown("### 📊 Predicted Class Distribution")
        dist_df = (
            preds["predicted_label"]
            .value_counts()
            .reset_index()
            .rename(columns={"index": "Class", "predicted_label": "Class", "count": "Flows"})
        )
        if "Flows" not in dist_df.columns and len(dist_df.columns) >= 2:
            dist_df.columns = ["Class", "Flows"]

        dist_df["Percentage"] = (dist_df["Flows"] / len(preds)) * 100.0

        fig_dist = px.bar(
            dist_df,
            x="Flows",
            y="Class",
            orientation="h",
            text=dist_df.apply(lambda r: f"{r['Flows']} ({r['Percentage']:.1f}%)", axis=1),
            color="Class",
            color_discrete_sequence=[CYAN, GREEN, AMBER, RED, LIGHT_CYAN, "#a370f7", "#ff6b81"],
        )
        fig_dist = _apply_dark_layout(
            fig_dist,
            title="Detected Traffic Classification Breakdown",
            height=max(260, len(dist_df) * 45),
        )
        fig_dist.update_layout(showlegend=False)
        fig_dist.update_yaxes(autorange="reversed")
        st.plotly_chart(fig_dist, use_container_width=True)

        # Leaf Support histogram (if tree/cascade)
        if selected_mode in {"cascade", "tree"}:
            st.markdown("### 📈 Decision Tree Leaf Support Distribution")
            fig_supp = px.histogram(
                x=preds["leaf_support"],
                nbins=40,
                color_discrete_sequence=[GREEN],
                labels={"x": "Leaf node training support", "count": "Flows"},
                log_y=True,
            )
            fig_supp = _apply_dark_layout(
                fig_supp,
                title="Leaf Support Distribution (log scale)",
                height=320,
            )
            st.plotly_chart(fig_supp, use_container_width=True)

        # Detailed Flow Predictions Table
        st.markdown("### 🔍 Flow-Level Predictions & Telemetry")

        display_df = pd.DataFrame(index=features_df.index)
        for col in ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]:
            if col in metadata_df.columns:
                display_df[col] = metadata_df[col]
        for col in metadata_df.columns:
            if col not in display_df.columns:
                display_df[col] = metadata_df[col]
        for col in raw_df.columns:
            if col not in display_df.columns and col not in features_df.columns:
                display_df[col] = raw_df[col]

        display_df["predicted_label"] = preds["predicted_label"]
        if selected_mode in {"cascade", "tree"}:
            display_df["initial_tree_label"] = preds["initial_tree_label"]
            display_df["leaf_support"] = preds["leaf_support"]
        if selected_mode == "cascade":
            display_df["routed_to_random_forest"] = preds["routed_to_random_forest"]

        display_df["per_flow_latency_ms"] = preds["per_flow_latency_ms"].round(3)

        col_filter, col_search = st.columns([2, 3])
        with col_filter:
            filter_choice = st.radio(
                "Filter Traffic",
                ["All Flows", "Attacks Only", "BENIGN Only"],
                horizontal=True,
            )
        with col_search:
            search_query = st.text_input("Search IP / Port / Class", placeholder="e.g. 192.168, 80, DoS...")

        filtered_df = display_df
        if filter_choice == "Attacks Only":
            filtered_df = filtered_df[filtered_df["predicted_label"] != "BENIGN"]
        elif filter_choice == "BENIGN Only":
            filtered_df = filtered_df[filtered_df["predicted_label"] == "BENIGN"]

        if search_query:
            mask = filtered_df.astype(str).apply(lambda row: row.str.contains(search_query, case=False).any(), axis=1)
            filtered_df = filtered_df[mask]

        st.caption(f"Displaying {len(filtered_df):,} of {len(display_df):,} flows")
        st.dataframe(filtered_df, use_container_width=True, hide_index=True)

        csv_data = display_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Predictions CSV",
            data=csv_data,
            file_name=f"ea_ids_{selected_mode}_predictions.csv",
            mime="text/csv",
        )

    ea_ids_traffic_detection_page()


# ════════════════════════════════════════════════════════════
#  PAGE — Energy & Resource Benchmarks (Milestone C)
# ════════════════════════════════════════════════════════════

elif page == "⚡ Energy & Resource Benchmarks":

    def energy_resource_benchmarks_page():
        st.markdown("## ⚡ Energy & Resource Benchmarks")
        st.markdown(
            f"<p style='color:{TEXT_DIM}'>"
            "Milestone C Empirical Evaluation · Fair Multi-Scale Benchmarks across 5 Canonical EA-IDS Architectures (79 Features)"
            "</p>",
            unsafe_allow_html=True,
        )
        st.divider()

        # Cache loading to avoid re-reading disk on every re-render
        @st.cache_data
        def _load_energy_data():
            if not os.path.exists(ENERGY_SUMMARY_PATH):
                return None, None
            try:
                s_df = pd.read_csv(ENERGY_SUMMARY_PATH)
            except Exception:
                s_df = None
            r_data = None
            if os.path.exists(ENERGY_RAW_PATH):
                try:
                    with open(ENERGY_RAW_PATH, "r", encoding="utf-8") as f:
                        r_data = json.load(f)
                except Exception:
                    r_data = None
            return s_df, r_data

        summary_df, raw_data = _load_energy_data()

        if summary_df is None or summary_df.empty:
            st.error(
                "❌ **Benchmark Artifacts Missing or Corrupt**\n\n"
                f"Could not load `{ENERGY_SUMMARY_PATH}`. Please run `captures/evaluation/benchmark_energy_carbon.py` "
                "to generate the Milestone C benchmark artifacts."
            )
            return

        # ────────────────────────────────────────────────────────────
        #  1. MANDATORY INTEGRITY STATUS & ESTIMATE DISCLOSURES
        # ────────────────────────────────────────────────────────────
        col_stat1, col_stat2 = st.columns(2)
        with col_stat1:
            st.warning(
                "⚠️ **Physical Measured Energy: UNAVAILABLE**\n\n"
                "Direct hardware-level electrical power measurement (e.g., Intel RAPL MSRs, NVIDIA NVML, or external physical power meters) "
                "is **unavailable** on this host platform (Windows 11 on AMD without userland energy drivers). "
                "**No physical watts, joules, or kilowatt-hours were measured directly.**",
                icon="⚠️",
            )
        with col_stat2:
            st.info(
                "ℹ️ **Energy & Carbon Metrics are Modeled Thermal Estimates (TDP Proxy)**\n\n"
                "All reported energy figures (μJ/flow) and carbon emissions (μg CO₂e/flow) are **modeled thermal proxies**, "
                "derived from process-level CPU utilization and rated package Thermal Design Power (45.0 W TDP, 10.0 W idle floor). "
                "**They do NOT represent measured electricity consumption.** Do not claim this proxy proves one model consumes less real electricity.",
                icon="ℹ️",
            )

        # ────────────────────────────────────────────────────────────
        #  2. HARDWARE & BENCHMARK ENVIRONMENT SUMMARY
        # ────────────────────────────────────────────────────────────
        with st.expander("🖥️ Benchmark Execution Environment & Hardware Specifications", expanded=True):
            env_info = raw_data.get("environment", {}) if raw_data else {}
            proto_info = raw_data.get("benchmark_protocol", {}) if raw_data else {}

            h_col1, h_col2, h_col3 = st.columns(3)
            with h_col1:
                st.markdown("**Host Architecture**")
                st.caption(f"OS: `{env_info.get('os_platform', 'Windows 11 Build 26200')}`")
                st.caption(f"CPU: `{env_info.get('processor', 'AMD64 Family 25 Model 80 Stepping 0')}`")
                st.caption(f"Cores: `{env_info.get('logical_cores', 12)} Logical Cores`")
            with h_col2:
                st.markdown("**Memory & Power Status**")
                st.caption(f"System RAM: `{env_info.get('total_physical_ram_gb', 15.41)} GB Total`")
                ac_stat = "Connected (AC)" if env_info.get("ac_power_connected", True) else "Battery"
                st.caption(f"Power: `{ac_stat} · Battery {env_info.get('battery_percent', 80)}%`")
                st.caption(f"GPU: `None (nvidia-smi unavailable)`")
            with h_col3:
                st.markdown("**Protocol & Benchmark Dataset**")
                st.caption(f"Test Slice: `Fixed 10,000 flows (Held-out CIC-IDS2017)`")
                st.caption(f"Schema: `79 Canonical Features · 25 Output Classes`")
                st.caption(f"Repetitions: `10 runs (b=1..1k), 5 runs (b=10k)`")

            st.caption(
                "📌 *Note: The benchmark was evaluated using a fixed 10,000-flow test slice extracted deterministically from "
                "reconstructed_test_indices.npy. Results depend on batch size, hardware architecture, and runtime system conditions.*"
            )

        # ────────────────────────────────────────────────────────────
        #  3. INTERACTIVE FILTERS: BATCH SIZE & MODELS
        # ────────────────────────────────────────────────────────────
        st.markdown("### 🎛️ Benchmark Selection & Comparison Controls")
        f_col1, f_col2 = st.columns([1, 2])

        available_batches = sorted(summary_df["batch_size"].unique())
        with f_col1:
            selected_batch = st.radio(
                "Select Evaluation Batch Size",
                available_batches,
                index=0,
                horizontal=True,
                format_func=lambda b: f"b = {b:,} ({'Streaming' if b == 1 else 'Micro' if b == 100 else 'Standard' if b == 1000 else 'High-Throughput'})",
            )
        with f_col2:
            all_models = list(summary_df["model"].unique())
            selected_models = st.multiselect(
                "Select Models to Compare",
                all_models,
                default=all_models,
            )

        if not selected_models:
            st.warning("Please select at least one model to display benchmarks.")
            return

        batch_df = summary_df[
            (summary_df["batch_size"] == selected_batch) & (summary_df["model"].isin(selected_models))
        ].copy()

        if batch_df.empty:
            st.warning(f"No benchmark records found for batch size b = {selected_batch}.")
            return

        # ────────────────────────────────────────────────────────────
        #  4. SUMMARY KPI METRIC CARDS FOR SELECTED BATCH
        # ────────────────────────────────────────────────────────────
        st.markdown(f"#### ⚡ Key Performance Indicators (Batch Size $b = {selected_batch:,}$)")
        kpi_cols = st.columns(5)

        fastest_row = batch_df.loc[batch_df["infer_per_flow_ms"].idxmin()]
        highest_tp_row = batch_df.loc[batch_df["inference_throughput_flows_sec"].idxmax()]
        lowest_mem_row = batch_df.loc[batch_df["process_working_set_peak_mb"].idxmin()]
        lowest_energy_row = batch_df.loc[batch_df["estimated_energy_proxy_uj_per_flow"].idxmin()]
        lowest_carbon_row = batch_df.loc[batch_df["estimated_carbon_proxy_ug_co2e_per_flow"].idxmin()]

        with kpi_cols[0]:
            st.metric(
                "Fastest Inference",
                f"{fastest_row['infer_per_flow_ms']:.4f} ms",
                delta=f"{fastest_row['model']}",
                delta_color="off",
            )
            st.caption(f"E2E: {fastest_row['total_per_flow_ms']:.4f} ms")
        with kpi_cols[1]:
            st.metric(
                "Peak Throughput",
                f"{highest_tp_row['inference_throughput_flows_sec']:,.0f} f/s",
                delta=f"{highest_tp_row['model']}",
                delta_color="off",
            )
            st.caption(f"E2E: {highest_tp_row['end_to_end_throughput_flows_sec']:,.0f} f/s")
        with kpi_cols[2]:
            st.metric(
                "Lowest Peak Memory",
                f"{lowest_mem_row['process_working_set_peak_mb']:.1f} MB",
                delta=f"{lowest_mem_row['model']}",
                delta_color="off",
            )
            st.caption(f"Avg RSS: {lowest_mem_row['process_working_set_mean_mb']:.1f} MB")
        with kpi_cols[3]:
            st.metric(
                "Lowest Est. Energy",
                f"{lowest_energy_row['estimated_energy_proxy_uj_per_flow']:.2f} μJ/fl",
                delta=f"{lowest_energy_row['model']} (TDP Proxy)",
                delta_color="off",
            )
            st.caption(f"Batch: {lowest_energy_row['estimated_energy_tdp_proxy_mj']:.2f} mJ")
        with kpi_cols[4]:
            st.metric(
                "Lowest Est. Carbon",
                f"{lowest_carbon_row['estimated_carbon_proxy_ug_co2e_per_flow']:.4f} μg",
                delta=f"{lowest_carbon_row['model']} (Proxy)",
                delta_color="off",
            )
            st.caption(f"CEA Grid factor 708 g/kWh")

        st.divider()

        # ────────────────────────────────────────────────────────────
        #  5. INTERACTIVE PLOTLY BENCHMARK VISUALIZATIONS
        # ────────────────────────────────────────────────────────────
        MODEL_COLORS = {
            "Decision Tree": CYAN,
            "Random Forest": "#a855f7",
            "DT + RF Cascade (T=3)": GREEN,
            "Original DNN": AMBER,
            "Class-Weighted DNN": RED,
        }

        tab_latency, tab_cpu_mem, tab_energy, tab_trends = st.tabs(
            [
                "📈 Latency & Throughput",
                "💻 CPU & Memory Footprint",
                "🌱 Estimated Energy & Carbon (Proxy)",
                "📊 Batch Scaling Trends (1 to 10k)",
            ]
        )

        with tab_latency:
            st.markdown(f"### Latency & Throughput Breakdown (Batch Size $b = {selected_batch:,}$)")
            st.caption(
                "**Inference Latency** isolates pure model evaluation (forward pass or tree traversal). "
                "**End-to-End Latency** includes preprocessing (median imputation for all models, plus standard scaling for DNNs)."
            )

            col_l1, col_l2 = st.columns(2)

            with col_l1:
                fig_lat = go.Figure()
                fig_lat.add_trace(
                    go.Bar(
                        x=batch_df["model"],
                        y=batch_df["infer_per_flow_ms"],
                        name="Inference Only (ms/fl)",
                        marker_color=[MODEL_COLORS.get(m, CYAN) for m in batch_df["model"]],
                        customdata=np.stack((
                            batch_df["infer_latency_std_ms"] / selected_batch,
                            batch_df["infer_latency_median_ms"] / selected_batch,
                            batch_df["infer_latency_p95_ms"] / selected_batch,
                        ), axis=-1),
                        hovertemplate=(
                            "<b>%{x}</b><br>"
                            "Inference Mean: %{y:.4f} ms/fl<br>"
                            "Std Dev: %{customdata[0]:.4f} ms<br>"
                            "Median: %{customdata[1]:.4f} ms<br>"
                            "P95: %{customdata[2]:.4f} ms<extra></extra>"
                        ),
                    )
                )
                fig_lat.add_trace(
                    go.Bar(
                        x=batch_df["model"],
                        y=batch_df["prep_per_flow_ms"],
                        name="Preprocessing (ms/fl)",
                        marker_color="#4a5568",
                        hovertemplate="<b>%{x}</b><br>Prep: %{y:.4f} ms/fl<extra></extra>",
                    )
                )
                fig_lat = _apply_dark_layout(
                    fig_lat,
                    title=f"Per-Flow Latency Breakdown (b={selected_batch:,})",
                    height=420,
                )
                fig_lat.update_layout(barmode="stack", yaxis_title="Latency (ms / flow)")
                st.plotly_chart(fig_lat, use_container_width=True)

            with col_l2:
                fig_tp = go.Figure()
                fig_tp.add_trace(
                    go.Bar(
                        x=batch_df["model"],
                        y=batch_df["inference_throughput_flows_sec"],
                        name="Inference Throughput (f/s)",
                        marker_color=[MODEL_COLORS.get(m, CYAN) for m in batch_df["model"]],
                        hovertemplate="<b>%{x}</b><br>Inference TP: %{y:,.0f} flows/s<extra></extra>",
                    )
                )
                fig_tp.add_trace(
                    go.Bar(
                        x=batch_df["model"],
                        y=batch_df["end_to_end_throughput_flows_sec"],
                        name="End-to-End Throughput (f/s)",
                        marker_color="#718096",
                        hovertemplate="<b>%{x}</b><br>E2E TP: %{y:,.0f} flows/s<extra></extra>",
                    )
                )
                fig_tp = _apply_dark_layout(
                    fig_tp,
                    title=f"Throughput Comparison (b={selected_batch:,})",
                    height=420,
                )
                fig_tp.update_layout(barmode="group", yaxis_title="Throughput (flows / second)")
                st.plotly_chart(fig_tp, use_container_width=True)

        with tab_cpu_mem:
            st.markdown(f"### Process CPU Utilization & Memory Footprint (Batch Size $b = {selected_batch:,}$)")
            st.info(
                "📌 **Process CPU Utilization Definition**: Measured via Windows NT `GetProcessTimes` "
                "(kernel time + user time) divided by (wall time × 12 logical cores). "
                "**This isolates the CPU consumption of the model process itself and is NOT total system-wide CPU utilization.**"
            )

            col_m1, col_m2 = st.columns(2)

            with col_m1:
                fig_cpu = px.bar(
                    batch_df,
                    x="model",
                    y="cpu_utilization_mean_pct",
                    color="model",
                    color_discrete_map=MODEL_COLORS,
                    text=batch_df["cpu_utilization_mean_pct"].apply(lambda v: f"{v:.1f}%"),
                )
                fig_cpu = _apply_dark_layout(
                    fig_cpu,
                    title=f"Process-Level CPU Utilization (b={selected_batch:,})",
                    height=420,
                )
                fig_cpu.update_layout(showlegend=False, yaxis_title="Process CPU Utilization (%)")
                st.plotly_chart(fig_cpu, use_container_width=True)

            with col_m2:
                fig_mem = go.Figure()
                fig_mem.add_trace(
                    go.Bar(
                        x=batch_df["model"],
                        y=batch_df["process_working_set_peak_mb"],
                        name="Peak Working Set (RSS)",
                        marker_color=[MODEL_COLORS.get(m, CYAN) for m in batch_df["model"]],
                        hovertemplate="<b>%{x}</b><br>Peak RSS: %{y:.1f} MB<extra></extra>",
                    )
                )
                fig_mem.add_trace(
                    go.Bar(
                        x=batch_df["model"],
                        y=batch_df["process_working_set_mean_mb"],
                        name="Mean Working Set (RSS)",
                        marker_color="#4a5568",
                        hovertemplate="<b>%{x}</b><br>Mean RSS: %{y:.1f} MB<extra></extra>",
                    )
                )
                fig_mem = _apply_dark_layout(
                    fig_mem,
                    title=f"Memory Footprint (b={selected_batch:,})",
                    height=420,
                )
                fig_mem.update_layout(barmode="group", yaxis_title="Resident Memory (MB)")
                st.plotly_chart(fig_mem, use_container_width=True)

        with tab_energy:
            st.markdown(f"### Estimated Proxy Energy & Carbon Footprint (Batch Size $b = {selected_batch:,}$)")
            st.warning(
                "⚠️ **Disclaimer**: The values below are **modeled thermal proxies**, calculated from process CPU utilization "
                "and rated 45.0 W AMD package TDP (10.0 W idle floor). **They are NOT physical electricity measurements.**"
            )

            col_e1, col_e2 = st.columns(2)

            with col_e1:
                fig_e = px.bar(
                    batch_df,
                    x="model",
                    y="estimated_energy_proxy_uj_per_flow",
                    color="model",
                    color_discrete_map=MODEL_COLORS,
                    text=batch_df["estimated_energy_proxy_uj_per_flow"].apply(
                        lambda v: f"{v:,.1f} μJ" if v >= 10 else f"{v:.2f} μJ"
                    ),
                )
                fig_e = _apply_dark_layout(
                    fig_e,
                    title=f"Estimated Proxy Energy per Flow (b={selected_batch:,})",
                    height=420,
                )
                fig_e.update_layout(showlegend=False, yaxis_title="Modeled Energy Proxy (μJ / flow)")
                st.plotly_chart(fig_e, use_container_width=True)

            with col_e2:
                fig_c = px.bar(
                    batch_df,
                    x="model",
                    y="estimated_carbon_proxy_ug_co2e_per_flow",
                    color="model",
                    color_discrete_map=MODEL_COLORS,
                    text=batch_df["estimated_carbon_proxy_ug_co2e_per_flow"].apply(
                        lambda v: f"{v:,.2f} μg" if v >= 1 else f"{v:.4f} μg"
                    ),
                )
                fig_c = _apply_dark_layout(
                    fig_c,
                    title=f"Estimated Proxy Carbon per Flow (b={selected_batch:,})",
                    height=420,
                )
                fig_c.update_layout(showlegend=False, yaxis_title="Modeled Carbon Proxy (μg CO₂e / flow)")
                st.plotly_chart(fig_c, use_container_width=True)

        with tab_trends:
            st.markdown("### 📊 Multi-Scale Batch Scaling Trends ($b = 1 \\to 10{,}000$)")
            st.caption(
                "Explore how throughput and latency scale as batch size expands from online single flow (b=1) "
                "to high-throughput saturation (b=10,000)."
            )

            trend_df = summary_df[summary_df["model"].isin(selected_models)].copy()

            col_t1, col_t2 = st.columns(2)

            with col_t1:
                fig_trend_tp = px.line(
                    trend_df,
                    x="batch_size",
                    y="inference_throughput_flows_sec",
                    color="model",
                    color_discrete_map=MODEL_COLORS,
                    markers=True,
                    log_x=True,
                    log_y=True,
                )
                fig_trend_tp = _apply_dark_layout(
                    fig_trend_tp,
                    title="Inference Throughput vs. Batch Size (Log-Log)",
                    height=420,
                )
                fig_trend_tp.update_layout(
                    xaxis_title="Batch Size (flows, Log Scale)",
                    yaxis_title="Throughput (flows / second, Log Scale)",
                )
                st.plotly_chart(fig_trend_tp, use_container_width=True)

            with col_t2:
                fig_trend_lat = px.line(
                    trend_df,
                    x="batch_size",
                    y="infer_per_flow_ms",
                    color="model",
                    color_discrete_map=MODEL_COLORS,
                    markers=True,
                    log_x=True,
                    log_y=True,
                )
                fig_trend_lat = _apply_dark_layout(
                    fig_trend_lat,
                    title="Per-Flow Inference Latency vs. Batch Size (Log-Log)",
                    height=420,
                )
                fig_trend_lat.update_layout(
                    xaxis_title="Batch Size (flows, Log Scale)",
                    yaxis_title="Inference Latency (ms / flow, Log Scale)",
                )
                st.plotly_chart(fig_trend_lat, use_container_width=True)

        st.divider()

        # ────────────────────────────────────────────────────────────
        #  6. EXACT COMPARISON DATA TABLE & DOWNLOAD
        # ────────────────────────────────────────────────────────────
        st.markdown(f"### 📋 Exact Metric Comparison Table (Batch Size $b = {selected_batch:,}$)")

        table_display = batch_df[[
            "model",
            "batch_size",
            "repetitions",
            "prep_per_flow_ms",
            "infer_per_flow_ms",
            "infer_latency_p95_ms",
            "total_per_flow_ms",
            "inference_throughput_flows_sec",
            "end_to_end_throughput_flows_sec",
            "cpu_utilization_mean_pct",
            "process_working_set_peak_mb",
            "estimated_energy_proxy_uj_per_flow",
            "estimated_carbon_proxy_ug_co2e_per_flow",
            "energy_measured_status",
        ]].copy()

        # Scale p95 to per-flow for consistency
        table_display["infer_latency_p95_ms"] = table_display["infer_latency_p95_ms"] / selected_batch

        table_display.columns = [
            "Model",
            "Batch",
            "Reps",
            "Prep (ms/fl)",
            "Inf Mean (ms/fl)",
            "Inf P95 (ms/fl)",
            "E2E Latency (ms/fl)",
            "Inf Throughput (f/s)",
            "E2E Throughput (f/s)",
            "Process CPU (%)",
            "Peak RSS (MB)",
            "Est. Energy (μJ/fl)",
            "Est. Carbon (μg CO₂e/fl)",
            "Measured Energy",
        ]

        table_display["Prep (ms/fl)"] = table_display["Prep (ms/fl)"].apply(lambda v: f"{v:.4f}")
        table_display["Inf Mean (ms/fl)"] = table_display["Inf Mean (ms/fl)"].apply(lambda v: f"{v:.4f}")
        table_display["Inf P95 (ms/fl)"] = table_display["Inf P95 (ms/fl)"].apply(lambda v: f"{v:.4f}")
        table_display["E2E Latency (ms/fl)"] = table_display["E2E Latency (ms/fl)"].apply(lambda v: f"{v:.4f}")
        table_display["Inf Throughput (f/s)"] = table_display["Inf Throughput (f/s)"].apply(lambda v: f"{v:,.0f}")
        table_display["E2E Throughput (f/s)"] = table_display["E2E Throughput (f/s)"].apply(lambda v: f"{v:,.0f}")
        table_display["Process CPU (%)"] = table_display["Process CPU (%)"].apply(lambda v: f"{v:.1f}%")
        table_display["Peak RSS (MB)"] = table_display["Peak RSS (MB)"].apply(lambda v: f"{v:.1f}")
        table_display["Est. Energy (μJ/fl)"] = table_display["Est. Energy (μJ/fl)"].apply(lambda v: f"{v:,.2f}")
        table_display["Est. Carbon (μg CO₂e/fl)"] = table_display["Est. Carbon (μg CO₂e/fl)"].apply(lambda v: f"{v:,.4f}")

        st.dataframe(table_display, use_container_width=True, hide_index=True)

        csv_bytes = summary_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📥 Download Milestone C Benchmark Summary CSV",
            data=csv_bytes,
            file_name="energy_carbon_benchmark_summary.csv",
            mime="text/csv",
        )

        st.divider()

        # ────────────────────────────────────────────────────────────
        #  7. METHODOLOGY, ASSUMPTIONS & DISCREPANCY AUDIT
        # ────────────────────────────────────────────────────────────
        with st.expander("📖 Methodology, Modeling Assumptions, Uncertainty & Integrity Statement"):
            st.markdown(
                """
                #### Experimental Methodology
                - **Warm-Up Protocol**: For every batch configuration, 2 to 3 unrecorded warm-up iterations were executed 
                  to eliminate cold-start cache line fills, CPU branch mispredictions, and TensorFlow XLA engine initialization.
                - **Process Resource Profiling**: Sampled at 5ms intervals via native Windows NT kernel APIs (`GetProcessTimes` 
                  and `GetProcessMemoryInfo`). Memory measures Resident Working Set (RSS). CPU utilization is process-specific 
                  and normalized by total wall time and 12 logical cores.
                - **Repeatability**: 10 independent repetitions for $b \\in [1, 100, 1000]$, and 5 repetitions for $b=10,000$.

                #### Energy Proxy Modeling Formulation
                Because direct hardware energy monitoring (RAPL MSR / NVML) is unavailable on this host platform, energy consumption 
                is estimated using an engineering thermal proxy:
                $$\\text{Power}_{\\text{est}} (W) = P_{\\text{idle}} + (P_{\\text{TDP}} - P_{\\text{idle}}) \\times \\frac{\\text{CPU Utilization}}{100}$$
                $$\\text{Energy}_{\\text{est}} (\\text{Joules}) = \\text{Power}_{\\text{est}} \\times T_{\\text{wall}}$$
                - **Package TDP ($P_{\\text{TDP}}$)**: Assumed $45.0\\,\\text{W}$ (AMD Ryzen mobile rated thermal envelope).
                - **Chassis Idle Power ($P_{\\text{idle}}$)**: Assumed $10.0\\,\\text{W}$.
                - **Uncertainty**: Estimated at $\\pm 35-50\\%$. Does not account for dynamic DVFS voltage curve transitions or DRAM memory bus power.

                #### Carbon Emission Modeling Formulation
                $$\\text{Carbon}_{\\text{est}} (\\text{g CO}_2\\text{e}) = \\frac{\\text{Energy}_{\\text{est}} (\\text{Joules})}{3,600,000\\,\\text{J/kWh}} \\times I_{\\text{grid}}$$
                - **Primary Grid Emission Factor ($I_{\\text{grid}}$)**: **708.0 g CO₂e/kWh** (Central Electricity Authority / CEA India CO₂ Baseline Database for Indian Power Sector, v19, 2023, reflecting national average for IST execution environment).
                - **International Comparison Factor**: **475.0 g CO₂e/kWh** (IEA Global Electricity Average 2023).
                - **Uncertainty**: Estimated at $\\pm 40-60\\%$ due to transmission and distribution losses (~15-20%) and time-of-day renewable generation fluctuations.

                #### Discrepancy & Verification Statement
                - **Audit Check**: All metric values in `captures/evaluation/energy_carbon_benchmark_summary.csv` and 
                  `captures/evaluation/methodology_report.md` were compared and verified to be in **100% agreement**.
                - **Dataset Integrity**: All tests operated on the canonical 79-feature schema on a fixed 10,000-flow test slice 
                  from the held-out test split of CIC-IDS2017.
                """
            )

    energy_resource_benchmarks_page()


# ════════════════════════════════════════════════════════════
#  PAGE — Live Monitoring (Prototype)
# ════════════════════════════════════════════════════════════

elif page == "📡 Live Monitoring (Prototype)":

    def live_monitoring_prototype_page():
        st.markdown("## 📡 Live Network Monitoring (Continuous Detection & Five-Model Comparison)")
        st.markdown(
            f"<p style='color:{TEXT_DIM}'>"
            "Continuous Passive Capture · 15-Second Inference Cycles · Default DT+RF Cascade · Five-Model Environmental Comparison"
            "</p>",
            unsafe_allow_html=True,
        )
        st.divider()

        # Authorization, Passive, Unlabeled, & Energy Proxy Safeguards Notice
        st.warning(
            "🛡️ **AUTHORIZATION & PASSIVE CAPTURE SAFEGUARDS**\n\n"
            "• **Explicit Authorization Mandatory**: Network packet capture must only be conducted on networks and interfaces where you possess verified, explicit administrative authorization.\n\n"
            "• **Strictly Passive Listen-Only**: Capture listens passively to traffic on the selected interface. It **never** scans networks, transmits or injects packets, alters packets, or probes remote hosts.\n\n"
            "• **Privacy Safeguards**: Packet payload inspection is disabled. Ephemeral flow data is stored in bounded memory buffers, and cycle CSVs are **deleted immediately upon inference**.\n\n"
            "• **Unlabeled Inference Notice**: Inferences produced on live captures are statistical model classifications on unlabeled packets, **not verified attack ground truth**.\n\n"
            "• **Energy & Carbon Proxy Notice**: Physical hardware energy counters are **UNAVAILABLE** on this host. Reported energy and carbon metrics are **modeled thermal proxy estimates** based on disclosed TDP assumptions (Idle=10.0W, TDP=45.0W, Grid=708.0 g CO₂e/kWh) from Milestone C.",
            icon="⚠️",
        )

        capture_mgr = LiveCaptureManager.get_instance(BASE_DIR)

        # Poll active session
        session = capture_mgr.poll_continuous_capture() if capture_mgr.session.is_continuous else capture_mgr.poll_capture()

        st.markdown("### ⚙️ Continuous Monitoring Configuration & Controls")

        col_iface, col_params = st.columns([3, 2])

        with col_iface:
            st.markdown("#### 1. Select Authorized Interface")

            col_b1, col_b2 = st.columns([1.6, 1.0])
            with col_b1:
                btn_auto_detect = st.button(
                    "🔍 Auto-detect active interface",
                    help="Auto-detect the active physical interface currently used for internet connectivity",
                )
            with col_b2:
                refresh_ifs = st.button(
                    "🔄 Refresh All",
                    help="Re-enumerate all host network adapters and re-run active interface detection",
                )

            # Re-enumerate interfaces on initial load or explicit refresh
            if "available_interfaces" not in st.session_state or refresh_ifs:
                with st.spinner("Enumerating network interfaces..."):
                    iface_data = capture_mgr.get_available_interfaces()
                    st.session_state["available_interfaces"] = iface_data
                    st.session_state["active_iface_detection"] = capture_mgr.detect_active_interface(iface_data)
                    st.session_state.pop("manual_interface_select", None)

            elif btn_auto_detect or "active_iface_detection" not in st.session_state:
                with st.spinner("Detecting active network interface..."):
                    iface_data = st.session_state.get("available_interfaces", {})
                    st.session_state["active_iface_detection"] = capture_mgr.detect_active_interface(iface_data)
                    st.session_state.pop("manual_interface_select", None)

            iface_data = st.session_state.get("available_interfaces", {})
            detection = st.session_state.get("active_iface_detection", {})

            if iface_data.get("status") == "error":
                st.error(f"❌ Interface enumeration failed: {iface_data.get('message')}")
                st.info(
                    "💡 **Requirement Note:** On Windows, packet capture requires the Npcap packet capture driver. "
                    "Ensure Npcap is installed with 'WinPcap API-compatible mode' enabled and run with proper permissions."
                )
                interfaces = []
            else:
                interfaces = iface_data.get("interfaces", [])

            # Display Detection Status Card
            det_status = detection.get("status", "NO_ROUTE")
            det_iface = detection.get("selected_interface")
            det_name = detection.get("interface_name", "Unknown")
            det_type = detection.get("interface_type", "Unknown")
            det_ip = detection.get("local_ip")
            det_gw = detection.get("gateway_ip")
            det_explanation = detection.get("explanation", "")
            det_warnings = detection.get("warnings", [])

            if det_status == "CONFIDENT" and det_iface:
                gw_text = f" | **Gateway:** `{det_gw}`" if det_gw else ""
                st.success(
                    f"🟢 **Detection Status:** Confident Detection\n\n"
                    f"• **Interface Name & Type:** {det_name} ({det_type})\n\n"
                    f"• **Local IPv4 Address:** `{det_ip or 'None'}`{gw_text}\n\n"
                    f"• **Selection Rationale:** {det_explanation}"
                )
            elif det_status == "VPN_DETECTED":
                st.warning(
                    f"🟠 **Detection Status:** VPN Tunnel Detected (Uncertainty Notice)\n\n"
                    f"• **Interface Name & Type:** {det_name} ({det_type})\n\n"
                    f"• **Local IPv4 Address:** `{det_ip or 'None'}`\n\n"
                    f"• **Selection Rationale:** {det_explanation}\n\n"
                    f"• **Manual Action Required:** An active VPN route was detected. Traffic may be encrypted. "
                    f"Please manually select the physical adapter or VPN tunnel under 'Choose another interface'."
                )
            elif det_status == "AMBIGUOUS":
                st.warning(
                    f"⚠️ **Detection Status:** Ambiguous / Multiple Active Routes\n\n"
                    f"• **Interface Name & Type:** {det_name} ({det_type})\n\n"
                    f"• **Local IPv4 Address:** `{det_ip or 'None'}`\n\n"
                    f"• **Selection Rationale:** {det_explanation}\n\n"
                    f"• **Manual Action Required:** Multiple network routes detected with competing priorities. "
                    f"Please select your target interface under 'Choose another interface'."
                )
            elif det_status == "NO_ROUTE":
                st.info(
                    f"⚪ **Detection Status:** No Active Default Route\n\n"
                    f"• **Interface Name & Type:** {det_name} ({det_type})\n\n"
                    f"• **Local IPv4 Address:** `{det_ip or 'None'}`\n\n"
                    f"• **Selection Rationale:** {det_explanation}\n\n"
                    f"• **Manual Action Required:** No active physical internet route was verified. "
                    f"Select an interface manually under 'Choose another interface' if capturing on a local or isolated network."
                )
            else:
                st.error(
                    f"🔴 **Detection Status:** {det_status}\n\n"
                    f"• **Interface Name & Type:** {det_name} ({det_type})\n\n"
                    f"• **Explanation:** {det_explanation}"
                )

            if det_warnings:
                for w in det_warnings:
                    st.caption(f"⚠️ {w}")

            # Build options list for dropdown
            iface_options = ["-- Select an Authorized Interface --"]
            iface_map = {}
            confident_index = 0

            for idx, iface in enumerate(interfaces, start=1):
                name = iface.get("name", "Unknown")
                desc = iface.get("description", "")
                cat = iface.get("adapter_type", "")
                cat_tag = f"[{cat}] " if cat else ""
                ips = iface.get("usable_ips", iface.get("ips", []))
                ip_str = f" [{', '.join(ips)}]" if ips else " [No IPv4]"

                label = f"{cat_tag}{name}{ip_str}"
                if desc and desc != name:
                    label += f" — {desc}"

                iface_options.append(label)
                iface_map[label] = iface

                if det_status == "CONFIDENT" and det_iface and iface.get("id") == det_iface.get("id"):
                    confident_index = idx

            is_confident = (det_status == "CONFIDENT" and det_iface is not None)
            
            # Determine active index in dropdown
            current_choice = st.session_state.get("manual_interface_select")
            if current_choice and current_choice in iface_options:
                active_index = iface_options.index(current_choice)
            elif confident_index > 0:
                active_index = confident_index
            else:
                active_index = 0

            user_has_overridden = bool(current_choice and confident_index > 0 and current_choice != iface_options[confident_index])
            
            # Manual Override Section
            with st.expander("⚙️ Choose another interface", expanded=(not is_confident or user_has_overridden)):
                chosen_label = st.selectbox(
                    "Select Network Interface (Manual Override)",
                    options=iface_options,
                    index=active_index,
                    disabled=(session.state == CaptureState.CAPTURING),
                    key="manual_interface_select",
                    help="Auto-detected active interface is preselected. Choose another interface here to manually override.",
                )

            selected_label = st.session_state.get("manual_interface_select", iface_options[active_index])
            selected_iface = iface_map.get(selected_label)

            if selected_iface:
                if is_confident and selected_iface.get("id") == det_iface.get("id"):
                    st.caption(f"✓ **Preselected Active Interface:** `{selected_iface.get('name')}` (`{selected_iface.get('id')}`)")
                else:
                    st.caption(f"⚙️ **Manual Interface Override:** `{selected_iface.get('name')}` (`{selected_iface.get('id')}`)")

        with col_params:
            st.markdown("#### 2. Models & Comparison Settings")

            model_choice = st.selectbox(
                "Primary Detector Model",
                options=[
                    "DT + RF Cascade (Threshold τ=3) [Default]",
                    "Decision Tree Baseline",
                    "Random Forest Baseline",
                    "Original DNN",
                    "Class-Weighted DNN",
                ],
                index=0,
                disabled=(session.state == CaptureState.CAPTURING),
                help="Source of the main live prediction stream. Cascade with τ=3 is the canonical EA-IDS baseline.",
            )

            detector_mode_map = {
                "DT + RF Cascade (Threshold τ=3) [Default]": "cascade",
                "Decision Tree Baseline": "tree",
                "Random Forest Baseline": "rf",
                "Original DNN": "dnn",
                "Class-Weighted DNN": "dnn_weighted",
            }
            primary_mode = detector_mode_map[model_choice]

            comparison_mode = st.checkbox(
                "⚡ Enable Five-Model Side-by-Side Comparison",
                value=False,
                disabled=(session.state == CaptureState.CAPTURING),
                help="Evaluate identical batch rows with all 5 models (DT, RF, Cascade, DNN, Class-Weighted DNN) to compare latency, CPU, and proxy energy.",
            )

            cycle_interval = st.number_input(
                "Target Processing Cadence (seconds)",
                min_value=5.0,
                max_value=60.0,
                value=15.0,
                step=5.0,
                disabled=(session.state == CaptureState.CAPTURING),
                help="Target cycle interval for harvesting eligible completed flows and running inference (default: 15.0s).",
            )

        st.divider()

        # Action Buttons
        col_btn_start, col_btn_stop, col_btn_reset, col_btn_export = st.columns([2, 1.5, 1.5, 2])

        with col_btn_start:
            start_disabled = (
                session.state == CaptureState.CAPTURING
                or selected_iface is None
            )
            if st.button("▶️ Start Continuous Capture", type="primary", disabled=start_disabled):
                if selected_iface is None:
                    st.error("Please explicitly select a valid network interface from the dropdown first.")
                else:
                    # Requirement 8: Recheck interface availability before starting capture
                    is_avail, avail_err = capture_mgr.validate_interface_available(selected_iface.get("id"))
                    if not is_avail:
                        st.error(f"❌ Interface Unavailable: {avail_err}")
                        st.info("💡 Click '🔄 Refresh All' above or select another active interface under 'Choose another interface'.")
                    else:
                        try:
                            capture_mgr.start_continuous_capture(
                                interface_id=selected_iface["id"],
                                interface_name=selected_iface.get("name", "Unknown"),
                                target_interval=cycle_interval,
                                primary_detector=primary_mode,
                                cascade_threshold=3,
                                comparison_mode=comparison_mode,
                            )
                            st.rerun()
                        except Exception as exc:
                            st.error(f"❌ Failed to start continuous capture: {exc}")

        with col_btn_stop:
            stop_disabled = (session.state != CaptureState.CAPTURING)
            if st.button("⏹️ Stop Capture", type="secondary", disabled=stop_disabled):
                capture_mgr.stop_continuous_capture()
                st.rerun()

        with col_btn_reset:
            if st.button("🔄 Reset / Clear Session"):
                capture_mgr.cleanup()
                st.session_state.pop("live_compat_preds", None)
                st.rerun()

        with col_btn_export:
            if session.cycles:
                csv_telemetry = capture_mgr.export_telemetry_csv()
                st.download_button(
                    label="📥 Export Telemetry CSV",
                    data=csv_telemetry,
                    file_name=f"greencyber_live_telemetry_{int(time.time())}.csv",
                    mime="text/csv",
                    help="Export cycle latency, throughput, CPU, and proxy carbon telemetry (no raw payloads).",
                )

        # ────────────────────────────────────────────────────────────
        # 7. Mandatory Visible Live-Analysis Sections (6 Tabs)
        # ────────────────────────────────────────────────────────────
        tab_status, tab_packets, tab_features, tab_preds, tab_comp, tab_telemetry = st.tabs([
            "📊 1. Capture Status",
            "📡 2. Live Packet Feed",
            "🔬 3. Flow Features (79)",
            "🎯 4. Live Predictions",
            "⚡ 5. Five-Model Comparison",
            "🌱 6. Energy & Resource Telemetry",
        ])

        # ── TAB 1: CAPTURE STATUS ───────────────────────────────────
        with tab_status:
            st.markdown("#### 📊 Capture State & Cadence Telemetry")

            if session.state == CaptureState.CAPTURING:
                st.info(
                    f"📡 **Continuous Passive Capture Active on `{session.interface_name}`** "
                    f"(Worker PID: `{session.pid}` · Elapsed: `{session.elapsed_seconds:.1f}s` · Cycles Harvested: `{len(session.cycles)}`)"
                )
            elif session.state in (CaptureState.COMPLETED, CaptureState.STOPPED):
                st.success(
                    f"⏹️ **Capture Session Stopped / Completed** "
                    f"(Elapsed: `{session.elapsed_seconds:.1f}s` · Total Packets: `{session.packets_captured}` · Cycles: `{len(session.cycles)}`)"
                )
            elif session.state == CaptureState.ERROR:
                st.error(f"❌ **Capture Error:** {session.error_message}")
            else:
                st.info("⚪ **Monitoring Inactive**: Select an authorized interface above and click '▶️ Start Continuous Capture'.")

            if session.incomplete_cycles_count > 0:
                st.warning(
                    f"⚠️ **Incomplete Comparison Cycles ({session.incomplete_cycles_count})**: One or more cycles failed "
                    "model execution and are flagged explicitly to maintain scientific integrity."
                )

            # Cadence Telemetry Cards (Row 1)
            row1_c1, row1_c2, row1_c3, row1_c4, row1_c5 = st.columns(5)
            with row1_c1:
                st.metric("Capture State", session.state.value)
            with row1_c2:
                st.metric("Target Cadence", f"{session.target_cycle_interval:.1f} s")
            with row1_c3:
                st.metric("Last Proc. Duration", f"{session.last_processing_duration:.2f} s")
            with row1_c4:
                st.metric("Processing Lag", f"{session.processing_lag:.2f} s")
            with row1_c5:
                st.metric("Delayed Cycles", session.delayed_cycles_count)

            # Flow & Buffer Telemetry Cards (Row 2)
            row2_c1, row2_c2, row2_c3, row2_c4, row2_c5 = st.columns(5)
            with row2_c1:
                st.metric("Packets Captured", session.packets_captured)
            with row2_c2:
                st.metric("Completed Flows", session.flows_extracted)
            with row2_c3:
                st.metric("Processed Flows", session.flows_accepted)
            with row2_c4:
                st.metric("Active Buffer Size", session.buffer_size_active)
            with row2_c5:
                st.metric("Dropped Flows", session.dropped_flows_total)

            # Session Configuration & Audit Summary
            with st.expander("ℹ️ Session Configuration & Feature Audit Details", expanded=False):
                st.markdown(
                    f"- **Selected Interface ID:** `{session.selected_interface or 'None'}`\n"
                    f"- **Interface Name:** `{session.interface_name}`\n"
                    f"- **Primary Detector:** `{session.primary_detector.upper()}` (Cascade Threshold τ={session.cascade_threshold})\n"
                    f"- **Five-Model Comparison Mode:** `{'Enabled' if session.comparison_mode else 'Disabled'}`\n"
                    f"- **Missing Feature Cells Count:** `{sum(session.missing_feature_counts.values())}`\n"
                    f"- **Non-Finite Feature Cells Count:** `{sum(session.non_finite_feature_counts.values())}`"
                )

        # ── TAB 2: LIVE PACKET FEED ─────────────────────────────────
        with tab_packets:
            st.markdown("#### 📡 Live Packet Feed (Metadata Stream)")
            st.caption(
                "Continuously refreshed newest-first table of captured packet headers. "
                "🔒 Packet payloads are strictly omitted to protect privacy. Uses bounded memory buffer (max 250 packets)."
            )

            pf_c1, pf_c2, pf_c3, pf_c4 = st.columns(4)
            with pf_c1:
                st.metric("Total Packets Captured", session.packets_captured)
            with pf_c2:
                st.metric("Packets Displayed", len(session.recent_packets))
            with pf_c3:
                st.metric("Buffer Capacity", "250 packets")
            with pf_c4:
                st.metric("Payload Inspection", "🔒 Disabled")

            if session.recent_packets:
                feed_records = list(reversed(session.recent_packets))
                feed_df = pd.DataFrame(feed_records)
                col_rename = {
                    "timestamp": "Timestamp",
                    "src_ip": "Source IP",
                    "src_port": "Source Port",
                    "dst_ip": "Destination IP",
                    "dst_port": "Destination Port",
                    "protocol": "Protocol",
                    "length_bytes": "Length (Bytes)",
                    "tcp_flags": "TCP Flags",
                    "flow_id": "Associated Flow ID",
                }
                disp_cols = [c for c in col_rename.keys() if c in feed_df.columns]
                feed_display = feed_df[disp_cols].rename(columns=col_rename)
                st.dataframe(feed_display, use_container_width=True, hide_index=True, height=420)
            else:
                st.info(
                    "ℹ️ No packet metadata in buffer yet. Packets captured during active listening "
                    "will appear here immediately (refreshes faster than the 15-second inference cadence)."
                )

        # ── TAB 3: FLOW FEATURES (79) ───────────────────────────────
        with tab_features:
            st.markdown("#### 🔬 Complete 79-Feature Canonical Inspection")
            st.caption(
                "Inspect all 79 canonical features in exact order from `feature_columns.json`. "
                "Clearly distinguishes raw extracted values from imputed model inputs (for trees/cascade) and scaled inputs (for DNNs)."
            )

            if session.inspected_flows:
                flow_labels = [
                    f"Flow {idx+1}: {f['flow_id']} ({f['timestamp']}) [Cycle {f['cycle_id']}]"
                    for idx, f in enumerate(session.inspected_flows)
                ]
                selected_flow_idx = st.selectbox(
                    "Select Eligible Completed Flow to Inspect:",
                    options=range(len(flow_labels)),
                    format_func=lambda i: flow_labels[i],
                    index=len(flow_labels) - 1,
                    help="Select any completed flow harvested from continuous capture.",
                )
                sel_flow = session.inspected_flows[selected_flow_idx]

                st.success(
                    "✅ **Schema Validated**: Exactly 79 canonical features extracted and verified in exact order "
                    "matching `models/ea_ids/feature_columns.json` before inference."
                )

                f_c1, f_c2, f_c3, f_c4, f_c5 = st.columns([1.8, 1.4, 0.8, 1.0, 1.0])
                with f_c1:
                    st.markdown('<div class="compact-metric">', unsafe_allow_html=True)
                    st.metric("Flow ID", sel_flow["flow_id"], help=sel_flow["flow_id"])
                    st.markdown('</div>', unsafe_allow_html=True)
                with f_c2:
                    st.markdown('<div class="compact-metric">', unsafe_allow_html=True)
                    st.metric("Completion Time", sel_flow["timestamp"])
                    st.markdown('</div>', unsafe_allow_html=True)
                with f_c3:
                    st.metric("Cycle ID", sel_flow["cycle_id"])
                with f_c4:
                    st.metric("Valid Raw Features", f"{sel_flow.get('valid_features', 79)} / 79")
                with f_c5:
                    st.metric("Imputed / Fixed", f"{sel_flow.get('imputed_features', 0)} / 79")

                df_79 = pd.DataFrame(sel_flow["table"])
                st.dataframe(df_79, use_container_width=True, hide_index=True, height=450)

                csv_flow_79 = df_79.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label=f"📥 Download 79-Feature Inspection CSV (Flow {selected_flow_idx + 1})",
                    data=csv_flow_79,
                    file_name=f"flow_{sel_flow['cycle_id']}_{selected_flow_idx + 1}_79features.csv",
                    mime="text/csv",
                )
            else:
                st.info(
                    "ℹ️ No completed flows available for 79-feature inspection yet. "
                    "Completed flows will appear here as soon as a 15-second inference cycle harvests them."
                )

        # ── TAB 4: LIVE PREDICTIONS ─────────────────────────────────
        with tab_preds:
            st.markdown(f"#### 🎯 Primary Detector Live Classifications (`{session.primary_detector.upper()}`)")
            st.caption(
                "Continuous stream of predictions from the selected primary detector. "
                "Statistical classifications on unlabeled traffic; NOT verified ground truth attacks."
            )

            if session.primary_class_counts:
                p_col1, p_col2 = st.columns([3, 2])
                with p_col1:
                    class_df = pd.DataFrame(
                        list(session.primary_class_counts.items()),
                        columns=["Traffic Class", "Flow Count"],
                    ).sort_values("Flow Count", ascending=False)
                    fig_classes = px.bar(
                        class_df,
                        x="Traffic Class",
                        y="Flow Count",
                        color="Traffic Class",
                        title="Live Traffic Class Distribution (Primary Detector)",
                    )
                    _apply_dark_layout(fig_classes, height=320)
                    st.plotly_chart(fig_classes, use_container_width=True)

                with p_col2:
                    st.markdown("##### Class Counts Breakdown")
                    st.dataframe(class_df, use_container_width=True, height=300)

            if session.primary_predictions_records:
                st.markdown("##### Primary Prediction Stream (Newest First)")
                p_records = list(reversed(session.primary_predictions_records))
                df_p = pd.DataFrame(p_records)
                rename_p = {
                    "flow_id": "Flow ID",
                    "timestamp": "Timestamp",
                    "primary_model": "Model Name",
                    "predicted_class": "Predicted Class",
                    "inference_latency_ms": "Latency (ms)",
                    "confidence_support": "Confidence / Support",
                    "cycle_id": "Cycle ID",
                }
                disp_p_cols = [c for c in rename_p.keys() if c in df_p.columns]
                st.dataframe(df_p[disp_p_cols].rename(columns=rename_p), use_container_width=True, hide_index=True, height=360)
            elif not session.primary_class_counts:
                st.info(
                    f"ℹ️ Waiting for first inference cycle with primary detector `{session.primary_detector.upper()}`. "
                    "Predictions will stream here every 15 seconds."
                )

        # ── TAB 5: FIVE-MODEL COMPARISON ────────────────────────────
        with tab_comp:
            st.markdown("#### ⚡ Five-Model Per-Flow Comparison (Side-by-Side)")

            if not session.comparison_mode:
                st.info(
                    "ℹ️ **Five-Model Side-by-Side Comparison is currently DISABLED.**\n\n"
                    "To evaluate all 5 models (Decision Tree, Random Forest, DT+RF Cascade, Original DNN, Class-Weighted DNN) "
                    "side-by-side on identical flow batches, enable **'⚡ Enable Five-Model Side-by-Side Comparison'** in Section 2 above "
                    "and start capture."
                )
            else:
                st.caption(
                    "Side-by-side evaluation of all five canonical models on the identical completed flow batch. "
                    "Preserves exact preprocessing paths: imputed unscaled for tree models, standard-scaled for DNNs."
                )

                if session.cycles and session.cycles[-1].get("agreement"):
                    agreement = session.cycles[-1].get("agreement", {})
                    agr_col1, agr_col2, agr_col3 = st.columns(3)
                    with agr_col1:
                        st.metric("5-Model Full Agreement Rate", f"{agreement.get('full_5model_agreement_pct', 0.0):.1f}%")
                    with agr_col2:
                        st.metric("Full Agreement Flows", agreement.get("full_5model_agreement_count", 0))
                    with agr_col3:
                        st.metric("Disagreement Flows", agreement.get("full_5model_disagreement_count", 0))

                if session.comparison_flows:
                    st.markdown("##### Per-Flow Comparison Table (1 Row Per Eligible Flow)")
                    comp_reversed = list(reversed(session.comparison_flows))
                    df_cf = pd.DataFrame(comp_reversed)
                    rename_cf = {
                        "flow_id": "Flow ID",
                        "timestamp": "Completion Time",
                        "decision_tree": "Decision Tree",
                        "random_forest": "Random Forest",
                        "dt_rf_cascade": "DT + RF Cascade",
                        "original_dnn": "Original DNN",
                        "class_weighted_dnn": "Class-Weighted DNN",
                        "five_model_agreement": "Agreement Across 5 Models",
                        "cycle_id": "Cycle ID",
                    }
                    disp_cf_cols = [c for c in rename_cf.keys() if c in df_cf.columns]
                    st.dataframe(df_cf[disp_cf_cols].rename(columns=rename_cf), use_container_width=True, hide_index=True, height=400)
                else:
                    st.info(
                        "ℹ️ Five-model comparison is enabled. Completed flow batches will be evaluated side-by-side "
                        "across all 5 models as cycles run."
                    )

        # ── TAB 6: ENERGY & RESOURCE TELEMETRY ──────────────────────
        with tab_telemetry:
            st.markdown("#### 🌱 Energy, Carbon & Resource Telemetry")

            # Mandatory Physical Energy Disclaimer (Requirement E)
            st.warning(
                "⚠️ **PHYSICAL HARDWARE ENERGY MEASUREMENT UNAVAILABLE**\n\n"
                "Physical hardware energy counters (RAPL MSR, IPMI, or NVML) are **UNAVAILABLE** on this host platform. "
                "All reported energy (µJ/flow) and carbon emissions (µg CO₂e/flow) metrics are **modeled thermal proxy estimates** "
                "derived from disclosed Milestone C parameters (P_idle = 10.0 W, P_TDP = 45.0 W, Grid Intensity = 708.0 g CO₂e/kWh).",
                icon="⚠️",
            )

            # Cycle History Table
            st.markdown("##### 🔄 Cycle History Table")
            if session.cycles:
                cycle_rows = []
                for c in reversed(session.cycles):
                    p_m = c.get("primary_metrics", {})
                    t_start = time.strftime("%H:%M:%S", time.localtime(c["timestamp"]))
                    dur = c.get("actual_processing_duration", 0.0)
                    t_end = time.strftime("%H:%M:%S", time.localtime(c["timestamp"] + dur))

                    status_str = "Completed"
                    if not c.get("is_complete", True):
                        status_str = f"Incomplete ({str(c.get('error_message', 'Error'))[:25]})"
                    elif c.get("is_delayed", False):
                        status_str = f"Delayed (+{c.get('processing_lag', 0.0):.2f}s)"

                    cycle_rows.append({
                        "Cycle ID": c.get("cycle_id"),
                        "Start Time": t_start,
                        "End Time": t_end,
                        "Batch Size": c.get("flows_completed", 0),
                        "Processed Flows": c.get("flows_processed", 0),
                        "Duration (s)": f"{dur:.3f}",
                        "Lag (s)": f"{c.get('processing_lag', 0.0):.3f}",
                        "Status": status_str,
                        "Primary Model": str(c.get("primary_detector", "")).upper(),
                        "Primary Latency (ms)": f"{p_m.get('inference_latency_ms', 0.0):.2f}",
                        "Throughput (f/s)": f"{p_m.get('throughput_flows_sec', 0.0):,.0f}",
                        "CPU Util (%)": f"{p_m.get('cpu_utilization_pct', 0.0):.1f}%",
                        "Proxy Energy (µJ/fl)": f"{p_m.get('modeled_energy_uj_per_flow', 0.0):.2f}",
                        "Proxy Carbon (µg/fl)": f"{p_m.get('modeled_carbon_ug_per_flow', 0.0):.4f}",
                        "Hardware Counter": "UNAVAILABLE",
                    })
                st.dataframe(pd.DataFrame(cycle_rows), use_container_width=True, hide_index=True)
            else:
                st.info("ℹ️ No cycle telemetry recorded yet. Each 15-second cycle will log duration, lag, and resource telemetry here.")

            # Distinguish Primary-Only from Five-Model Telemetry
            st.divider()
            st.markdown("##### ⚡ Resource Telemetry Breakdown (Latest Cycle)")

            telem_view = st.radio(
                "Select Telemetry Scope:",
                options=["Primary Detector Only", "Five-Model Side-by-Side Comparison"],
                horizontal=True,
                help="Distinguish primary detector production measurements from five-model comparative benchmarks.",
            )

            if telem_view == "Primary Detector Only":
                if session.cycles:
                    latest_p = session.cycles[-1].get("primary_metrics", {})
                    if latest_p:
                        prim_df = pd.DataFrame([{
                            "Detector Scope": "Primary Detector (Production Path)",
                            "Model Name": str(latest_p.get("model", "")).upper(),
                            "Preprocessing": "Canonical Baseline",
                            "Latency (ms)": f"{latest_p.get('inference_latency_ms', 0.0):.2f}",
                            "Per-Flow (ms)": f"{latest_p.get('per_flow_latency_ms', 0.0):.4f}",
                            "Throughput (flows/sec)": f"{latest_p.get('throughput_flows_sec', 0.0):,.0f}",
                            "CPU Utilization (%)": f"{latest_p.get('cpu_utilization_pct', 0.0):.1f}%",
                            "Peak RSS (MB)": f"{latest_p.get('working_set_peak_mb', 0.0):.1f}",
                            "Modeled Proxy Energy (µJ/flow)": f"{latest_p.get('modeled_energy_uj_per_flow', 0.0):.2f}",
                            "Modeled Proxy Carbon (µg CO₂e/flow)": f"{latest_p.get('modeled_carbon_ug_per_flow', 0.0):.4f}",
                            "Physical Counter": "UNAVAILABLE (No Hardware RAPL/MSR)",
                        }])
                        st.dataframe(prim_df, use_container_width=True, hide_index=True)
                else:
                    st.info("ℹ️ No primary telemetry available yet.")
            else:
                if session.cycles:
                    latest_comp = session.cycles[-1].get("comparison_metrics", {})
                    if latest_comp:
                        comp_t_rows = []
                        for m_name, m_data in latest_comp.items():
                            comp_t_rows.append({
                                "Model Mode": m_name,
                                "Preprocessing Scheme": m_data.get("preprocessing"),
                                "Latency (ms)": f"{m_data.get('inference_latency_ms', 0.0):.2f}",
                                "Per-Flow (ms)": f"{m_data.get('per_flow_latency_ms', 0.0):.4f}",
                                "Throughput (f/s)": f"{m_data.get('throughput_flows_sec', 0.0):,.0f}",
                                "CPU Util (%)": f"{m_data.get('cpu_utilization_pct', 0.0):.1f}%",
                                "Peak RSS (MB)": f"{m_data.get('working_set_peak_mb', 0.0):.1f}",
                                "Proxy Energy (µJ/flow)": f"{m_data.get('modeled_energy_uj_per_flow', 0.0):.2f}",
                                "Proxy Carbon (µg CO₂e/flow)": f"{m_data.get('modeled_carbon_ug_per_flow', 0.0):.4f}",
                                "Physical Counter": m_data.get("energy_measured_status", "UNAVAILABLE"),
                            })
                        st.dataframe(pd.DataFrame(comp_t_rows), use_container_width=True, hide_index=True)
                    else:
                        st.info("ℹ️ Five-model comparison was not executed on the latest cycle. Enable comparison mode in Section 2.")
                else:
                    st.info("ℹ️ No comparison telemetry recorded yet.")

        # Continuous Refresh Loop while capturing
        if session.state == CaptureState.CAPTURING:
            st.info(
                f"📡 **Continuous Passive Capture in Progress on `{session.interface_name}`...** "
                f"(Worker PID: {session.pid} · Elapsed: {session.elapsed_seconds:.1f}s · Cycles: {len(session.cycles)}) — "
                "Packet feed updates in real-time; completed flows are harvested and evaluated on the 15-second cadence.",
                icon="⏳",
            )
            time.sleep(1)
            st.rerun()

        elif session.state in (CaptureState.COMPLETED, CaptureState.STOPPED) and session.packets_captured == 0:
            st.info("ℹ️ Monitoring finished, but 0 packets were received on the selected network adapter during the capture window.")

    live_monitoring_prototype_page()


