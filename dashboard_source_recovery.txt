"""
WTMC2021 Network Intrusion Detection Dashboard
===============================================
Streamlit app for visualising saved model metrics and classifying
network flows from uploaded CSV files.

Run:  streamlit run app.py
"""

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from helpers import load_bundle, predict, validate_csv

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

/* ── Global ─────────────────────────────────── */
html, body, [class*="st-"] {
    font-family: 'Inter', sans-serif;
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
    border-radius: 14px;
    padding: 18px 22px;
    box-shadow: 0 0 24px rgba(0, 212, 255, 0.06);
    transition: border-color 0.3s, box-shadow 0.3s;
}
div[data-testid="stMetric"]:hover {
    border-color: rgba(0, 212, 255, 0.30);
    box-shadow: 0 0 32px rgba(0, 212, 255, 0.12);
}
div[data-testid="stMetric"] label {
    color: #7a8ba8 !important;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {
    color: #00d4ff !important;
    font-weight: 700;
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

# Colour palette
CYAN = "#00d4ff"
GREEN = "#00ff88"
AMBER = "#ffaa00"
RED = "#ff4757"
LIGHT_CYAN = "#7dd8f0"
TEXT_DIM = "#7a8ba8"

# ════════════════════════════════════════════════════════════
# Load model bundle (cached)
# ════════════════════════════════════════════════════════════


@st.cache_resource
def _load():
    return load_bundle(BUNDLE_PATH)


try:
    bundle = _load()
except Exception as exc:
    st.error(f"**Failed to load model bundle:** {exc}")
    st.info("Ensure `rf_model_bundle.joblib` is in the project directory.")
    st.stop()

model = bundle["model"]
features = bundle["features"]
classes = bundle["classes"]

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
    "🔍 Predict from CSV",
    "🛰️ Live Traffic Predictions",
],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown(
        f"<small style='color:{TEXT_DIM}'>"
        "**Model** Random Forest<br>"
        f"**Features** {len(features)} · **Classes** {len(classes)}<br>"
        "**Dataset** CICIDS2017 (WTMC2021)"
        "</small>",
        unsafe_allow_html=True,
    )

# ════════════════════════════════════════════════════════════
#  PAGE — Overview
# ════════════════════════════════════════════════════════════

         
if page == "🏠 Overview":
    st.markdown("## 🛡️ Network Intrusion Detection Dashboard")
    st.markdown(
        "**WTMC2021** · CICIDS2017 cleaned dataset · "
        "Three Phase 4 models evaluated on 54 features"
    )
    st.divider()

    st.markdown("### 📈 Test-Set Performance")
    st.info(
        "Previously measured test-set results, not live evaluation. "
        "These are saved Phase 4 metrics."
    )

    model_metrics = {
        "Random Forest": {
            "accuracy": 0.9985273515,
            "macro_f1": 0.8689288603,
            "weighted_f1": 0.9985008499,
        },
        "Decision Tree": {
            "accuracy": 0.9984078669,
            "macro_f1": 0.8650185153,
            "weighted_f1": 0.9984314178,
        },
        "DNN": {
            "accuracy": 0.9930489798,
            "macro_f1": 0.6950833091,
            "weighted_f1": 0.9926152824,
        },
    }

    model_columns = st.columns(3)
    for column, (name, metrics) in zip(
        model_columns, model_metrics.items()
    ):
        with column:
            st.markdown(f"#### {name}")
            st.metric("Test Accuracy", f"{metrics['accuracy']:.2%}")
            st.metric("Macro F1", f"{metrics['macro_f1']:.4f}")
            st.metric("Weighted F1", f"{metrics['weighted_f1']:.4f}")

    st.divider()
    st.markdown("### 🔧 Model Summary")

    summary_columns = st.columns(3)
    summaries = [
        ("Random Forest", "54 features", "15 output classes"),
        ("Decision Tree", "54 features", "15 output classes"),
        ("DNN", "54 features", "15 output classes"),
    ]

    for column, (name, feature_text, class_text) in zip(
        summary_columns, summaries
    ):
        with column:
            st.markdown(f"**{name}**")
            st.write(feature_text)
            st.write(class_text)

    st.caption(
        "These are the three Phase 4 models. The original dashboard "
        "bundle used by Predict from CSV remains a separate model."
    )

    st.divider()
    st.markdown("### 🏷️ Supported Attack Labels")

    col_a, col_b = st.columns(2)
    half = len(classes) // 2 + len(classes) % 2

    with col_a:
        st.dataframe(
            pd.DataFrame({
                "#": range(1, half + 1),
                "Label": classes[:half],
            }),
            use_container_width=True,
            hide_index=True,
        )

    with col_b:
        rest = classes[half:]
        st.dataframe(
            pd.DataFrame({
                "#": range(half + 1, half + 1 + len(rest)),
                "Label": rest,
            }),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("📋 View all 54 input features"):
        feat_df = pd.DataFrame({
            "#": range(1, len(features) + 1),
            "Feature name": features,
        })
        st.dataframe(
            feat_df,
            use_container_width=True,
            hide_index=True,
        )




# ════════════════════════════════════════════════════════════
#  PAGE — Per-Class Evaluation
# ════════════════════════════════════════════════════════════

elif page == "📊 Per-Class Evaluation":
    st.markdown("## 📊 Per-Class Evaluation")
    st.info(
        "Metrics below were computed on the **held-out test set** during "
        "training.  They are historical measurements, not a live evaluation.",
        icon="ℹ️",
    )

    tab_metrics, tab_cm = st.tabs(
        ["🎯 Precision / Recall / F1", "🗺️ Confusion Matrix"]
    )

    # ── Tab 1: Per-class metrics ────────────────────────────
    with tab_metrics:
        if os.path.exists(REPORT_PATH):
            report = pd.read_csv(REPORT_PATH, index_col=0)
            # Separate per-class rows from summary rows
            summary_labels = {"accuracy", "macro avg", "weighted avg"}
            per_class = report.loc[
                ~report.index.isin(summary_labels)
            ].copy()
            per_class.index.name = "Class"

            # ── Interactive bar chart ───────────────────────
            st.markdown("#### F1 Score by Class")
            if "f1-score" in per_class.columns:
                chart_df = per_class[["f1-score"]].copy()
                chart_df = chart_df.sort_values("f1-score", ascending=True)
                chart_df["colour"] = chart_df["f1-score"].apply(
                    lambda v: GREEN if v >= 0.90 else (AMBER if v >= 0.60 else RED)
                )

                fig_f1 = go.Figure(
                    go.Bar(
                        y=chart_df.index,
                        x=chart_df["f1-score"],
                        orientation="h",
                        marker_color=chart_df["colour"],
                        hovertemplate="%{y}<br>F1: %{x:.4f}<extra></extra>",
                    )
                )
                _apply_dark_layout(
                    fig_f1,
                    title="F1 Score per Class (test set)",
                    height=max(400, len(chart_df) * 26),
                )
                fig_f1.update_xaxes(range=[0, 1.05], title_text="F1 Score")
                st.plotly_chart(fig_f1, use_container_width=True)

            # ── Grouped precision / recall / F1 ────────────
            st.markdown("#### Precision · Recall · F1 Comparison")
            metric_cols = [
                c for c in ("precision", "recall", "f1-score") if c in per_class.columns
            ]
            if metric_cols:
                melted = per_class[metric_cols].reset_index().melt(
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
                    title="Precision / Recall / F1 (test set)",
                    height=max(500, len(per_class) * 30),
                )
                fig_comp.update_xaxes(range=[0, 1.05])
                st.plotly_chart(fig_comp, use_container_width=True)

            # ── Data table ──────────────────────────────────
            st.markdown("#### Full Classification Report")
            display_report = report.copy()
            display_report["support"] = display_report["support"].apply(
                lambda v: f"{int(v):,}" if pd.notna(v) else ""
            )
            st.dataframe(
                display_report.style.format(
                    {
                        "precision": "{:.4f}",
                        "recall": "{:.4f}",
                        "f1-score": "{:.4f}",
                    },
                    na_rep="",
                ),
                use_container_width=True,
            )
        else:
            st.warning(
                "`rf_per_class_report.csv` not found. "
                "Add the saved classification report to this folder."
            )

    # ── Tab 2: Confusion matrix ─────────────────────────────
    with tab_cm:
        if os.path.exists(CM_PATH):
            cm_raw = pd.read_csv(CM_PATH, index_col=0)

            view = st.radio(
                "View",
                ["Raw counts (log scale)", "Normalised (%)"],
                horizontal=True,
            )

            if view.startswith("Raw"):
                z_vals = np.log1p(cm_raw.values).tolist()
                hover_vals = cm_raw.values.tolist()
                cbar_title = "log₁₀(count+1)"
            else:
                row_sums = cm_raw.values.sum(axis=1, keepdims=True)
                row_sums = np.where(row_sums == 0, 1, row_sums)
                normed = (cm_raw.values / row_sums * 100)
                z_vals = normed.tolist()
                hover_vals = normed.tolist()
                cbar_title = "% of true class"

            labels = cm_raw.columns.tolist()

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
                        title=cbar_title,
                        titlefont=dict(color="#a0aab8"),
                        tickfont=dict(color="#a0aab8"),
                    ),
                )
            )
            _apply_dark_layout(
                fig_cm,
                title="Confusion Matrix (test set)",
                height=max(600, len(labels) * 28),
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
            with st.expander("View raw confusion matrix table"):
                st.dataframe(cm_raw, use_container_width=True)
        else:
            st.warning(
                "`rf_confusion_matrix.csv` not found. "
                "Add the saved confusion matrix to this folder."
            )


# ════════════════════════════════════════════════════════════
#  PAGE — Predict from CSV
# ════════════════════════════════════════════════════════════

elif page == "🔍 Predict from CSV":
    st.markdown("## 🔍 Predict from Uploaded CSV")
    st.markdown(
        "Upload a CSV containing the **54 model features**.  "
        "Extra columns (e.g. `Label`) are ignored.  "
        "The model predicts one of **25 traffic-class labels** per row."
    )
    st.info(
        "Predictions are model outputs on the uploaded file — "
        "**not** live network monitoring.",
        icon="ℹ️",
    )

    uploaded = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="CSV must include the 54 training features.",
    )

    if uploaded is not None:
        try:
            data = pd.read_csv(uploaded)
            st.caption(
                f"Loaded **{len(data):,}** rows × **{len(data.columns)}** columns"
            )

            # ── Validation ──────────────────────────────────
            X, errors, warnings = validate_csv(data, features)

            for err in errors:
                st.error(err, icon="🚫")
            for warn in warnings:
                st.warning(warn, icon="⚠️")

            if X is not None:
                # ── Predictions ─────────────────────────────
                with st.spinner("Running Random Forest predictions…"):
                    labels, confidence = predict(model, X, classes)

                results = data.copy()
                results.insert(0, "Predicted_Label", labels)
                if confidence is not None:
                    results.insert(1, "Confidence", np.round(confidence, 4))

                st.success(
                    f"✅ Predicted **{len(results):,}** rows successfully.",
                    icon="✅",
                )

                # ── Summary metrics ────────────────────────
                unique_labels = pd.Series(labels)
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Rows Predicted", f"{len(results):,}")
                mc2.metric("Unique Classes", str(unique_labels.nunique()))
                if confidence is not None:
                    mc3.metric(
                        "Mean Confidence",
                        f"{confidence.mean():.2%}",
                    )

                st.divider()

                # ── Class distribution chart ────────────────
                st.markdown("### 📊 Predicted Class Distribution")
                dist = unique_labels.value_counts().reset_index()
                dist.columns = ["Class", "Count"]
                dist = dist.sort_values("Count", ascending=True)

                fig_dist = go.Figure(
                    go.Bar(
                        y=dist["Class"],
                        x=dist["Count"],
                        orientation="h",
                        marker_color=CYAN,
                        hovertemplate="%{y}: %{x:,} rows<extra></extra>",
                    )
                )
                _apply_dark_layout(
                    fig_dist,
                    title="Predicted label counts",
                    height=max(350, len(dist) * 26),
                )
                st.plotly_chart(fig_dist, use_container_width=True)

                # ── Confidence histogram ────────────────────
                if confidence is not None:
                    st.markdown("### 📈 Prediction Confidence Distribution")
                    fig_conf = px.histogram(
                        x=confidence,
                        nbins=50,
                        color_discrete_sequence=[GREEN],
                        labels={"x": "Max-class probability", "count": "Rows"},
                    )
                    _apply_dark_layout(
                        fig_conf,
                        title="Per-row prediction confidence",
                        height=350,
                    )
                    fig_conf.update_xaxes(range=[0, 1.02])
                    st.plotly_chart(fig_conf, use_container_width=True)

                st.divider()

                # ── Results table ───────────────────────────
                st.markdown("### 🗂️ Prediction Results (first 200 rows)")
                st.dataframe(
                    results.head(200), use_container_width=True, hide_index=True
                )

                # ── Download ────────────────────────────────
                csv_bytes = results.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "⬇️  Download Full Predictions CSV",
                    data=csv_bytes,
                    file_name="intrusion_predictions.csv",
                    mime="text/csv",
                )

        except Exception as exc:
            st.error(f"Could not process this file: {exc}", icon="🚫")






elif page == "🛰️ Live Traffic Predictions":

    @st.fragment(run_every="10s")
    def live_predictions_page():
        st.markdown("## 🛰️ Live Traffic Predictions")
        st.caption("Refreshes every 10 seconds while this page is open.")

        predictions_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "captures",
            "live",
            "monitoring",
            "predictions",
            "combined_live_predictions.csv",
        )

        if not os.path.exists(predictions_path):
            st.warning(
                "No monitoring report found. Start "
                "run_monitoring_loop.py to generate predictions."
            )
            return

        try:
            live_df = pd.read_csv(predictions_path)

            if live_df.empty:
                st.info("The monitoring report contains no flows.")
                return

            required = [
                "random_forest_prediction",
                "decision_tree_prediction",
                "dnn_prediction",
                "all_models_agree",
            ]
            missing = [col for col in required if col not in live_df.columns]

            if missing:
                st.error("Missing report columns: " + ", ".join(missing))
                return

            agree_mask = (
                live_df["all_models_agree"]
                .astype(str)
                .str.lower()
                .isin(["true", "1", "yes"])
            )
            disagreements = live_df.loc[~agree_mask].copy()

            c1, c2, c3 = st.columns(3)
            c1.metric("Flows in Latest Capture", f"{len(live_df):,}")
            c2.metric("All Models Agree", f"{int(agree_mask.sum()):,}")
            c3.metric("Models Disagree", f"{int((~agree_mask).sum()):,}")

            st.warning(
                "EXPERIMENTAL: these predictions are not confirmed attacks. "
                "Live feature compatibility, including the CWE/CWR flag "
                "mapping, has not been fully validated."
            )

            st.markdown("### Predictions by Model")
            model_cols = st.columns(3)
            model_columns = [
                ("Random Forest", "random_forest_prediction"),
                ("Decision Tree", "decision_tree_prediction"),
                ("DNN", "dnn_prediction"),
            ]

            for column, (model_name, prediction_col) in zip(
                model_cols, model_columns
            ):
                counts = (
                    live_df[prediction_col]
                    .fillna("Unknown")
                    .value_counts()
                    .rename_axis("Prediction")
                    .reset_index(name="Flows")
                )
                column.markdown(f"**{model_name}**")
                column.dataframe(
                    counts, use_container_width=True, hide_index=True
                )

            st.markdown("### Model Disagreements")
            if disagreements.empty:
                st.success("All three models agree on every flow in this capture.")
            else:
                st.dataframe(
                    disagreements, use_container_width=True, hide_index=True
                )

            st.markdown("### All Flow Predictions")
            st.dataframe(
                live_df, use_container_width=True, hide_index=True
            )

            st.download_button(
                "Download Latest Predictions CSV",
                data=live_df.to_csv(index=False).encode("utf-8"),
                file_name="combined_live_predictions.csv",
                mime="text/csv",
            )

        except Exception as exc:
            st.warning(
                "The report may be updating. It will be retried automatically. "
                f"Details: {exc}"
            )

    live_predictions_page()
