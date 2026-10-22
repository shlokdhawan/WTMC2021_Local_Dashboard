# 🛡️ WTMC2021 Network Intrusion Detection Dashboard

> A local Streamlit dashboard for the **WTMC2021-cleaned CICIDS2017** intrusion
> detection dataset.  Visualise pre-computed model performance and classify
> network flows from uploaded CSV files — no Colab or cloud connection required.

---

## ✨ Features

| Area | Details |
|------|---------|
| **Model overview** | Test accuracy, macro F1, weighted F1 from saved metrics |
| **Per-class evaluation** | Interactive Plotly bar charts for precision / recall / F1, sortable data table |
| **Confusion matrix** | Plotly heatmap with log-scale toggle and normalised-% view |
| **CSV prediction** | Upload new network-flow CSVs → get predicted labels + per-row confidence |
| **Validation** | Checks for missing columns, non-numeric values, NaN, and ±Inf |
| **Download** | One-click CSV export of prediction results |

> **Note:** This dashboard does **not** perform live network capture.  All
> analysis is based on uploaded CSV files or previously saved test-set metrics.

---

## 📋 Prerequisites

- **Python 3.10 or 3.11** recommended
- **Windows 10 / 11** with PowerShell (macOS / Linux also work)
- Internet connection for initial dependency installation only

---

## 🚀 Quick Start (Windows PowerShell)

```powershell
# 1 — Open a PowerShell terminal and navigate to the project folder
cd "C:\path\to\WTMC2021_Local_Dashboard"

# 2 — Create a virtual environment
python -m venv .venv

# 3 — Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 4 — Install runtime dependencies
pip install -r requirements.txt

# 5 — Launch the dashboard
streamlit run app.py
```

The dashboard opens automatically at **http://localhost:8501**.

---

## 🧪 Running Tests

```powershell
# Inside the activated virtual environment
pip install pytest

pytest tests/ -v
```

All tests load the saved model bundle and exercise validation, prediction, and
artifact-loading logic.

---

## 📁 Project Structure

```
WTMC2021_Local_Dashboard/
├── .streamlit/
│   └── config.toml              # Dark cybersecurity theme
├── tests/
│   └── test_helpers.py          # Pytest suite for helpers module
├── app.py                       # Streamlit dashboard (UI layer)
├── helpers.py                   # Testable logic: load, validate, predict
├── rf_model_bundle.joblib       # Trained Random Forest + metadata
├── rf_per_class_report.csv      # Precision / recall / F1 per class
├── rf_confusion_matrix.csv      # 25×25 confusion matrix
├── requirements.txt             # Runtime Python dependencies
└── README.md                    # This file
```

---

## 🔑 Key Design Decisions

1. **No retraining** — the app loads the saved `rf_model_bundle.joblib` and
   never modifies it.
2. **Metric provenance** — previously measured test-set metrics are clearly
   labelled so they are not confused with predictions on new data.
3. **Prediction confidence** — the Random Forest supports `predict_proba`,
   so per-row max-class probability is shown alongside the predicted label.
4. **54 features, exact order** — the input CSV must contain all 54 original
   unscaled CICIDS2017 features. Extra columns (e.g. `Label`) are ignored.
5. **Local-only** — all artifacts are bundled in the project folder.  No
   Google Colab notebook or cloud API is required.

---

## 📄 License

This project is for academic / research use.  The CICIDS2017 dataset is
provided by the Canadian Institute for Cybersecurity (UNB).
