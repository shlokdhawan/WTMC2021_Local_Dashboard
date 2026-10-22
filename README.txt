WTMC2021 Local Dashboard

Requirements:
- Python 3.10 or 3.11 recommended
- Internet connection for initial dependency installation

Install:
    python -m venv .venv

Windows PowerShell:
    .\.venv\Scripts\Activate.ps1

macOS/Linux:
    source .venv/bin/activate

Install packages:
    python -m pip install -r requirements.txt

Run:
    streamlit run app.py

The Random Forest uses the original 54 unscaled features.
The displayed baseline metrics were measured previously on the test set.
Predictions from newly uploaded CSV files are model outputs, not proof
that the model will generalize to real network traffic.
