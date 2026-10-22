"""
Shared helper functions for the WTMC2021 Intrusion Detection Dashboard.
Separated from app.py so they can be unit-tested without importing Streamlit.
"""

import pandas as pd
import numpy as np
import joblib


# ── Model Bundle ────────────────────────────────────────────


def load_bundle(path: str) -> dict:
    """Load the saved model bundle and validate required keys.

    Returns
    -------
    dict
        Must contain *model*, *features*, *classes*.
        May also contain *model_name*, *test_accuracy*, *test_macro_f1*,
        *test_weighted_f1*.

    Raises
    ------
    FileNotFoundError
        If *path* does not exist.
    ValueError
        If a required key is missing from the bundle.
    """
    bundle = joblib.load(path)
    for key in ("model", "features", "classes"):
        if key not in bundle:
            raise ValueError(f"Model bundle is missing required key: '{key}'")
    return bundle


# ── CSV Validation ──────────────────────────────────────────


def validate_csv(df: pd.DataFrame, features: list):
    """Validate an uploaded DataFrame against the expected 54-feature schema.

    Parameters
    ----------
    df : pd.DataFrame
        Raw uploaded data (may contain extra columns like *Label*).
    features : list[str]
        Ordered list of 54 expected feature column names.

    Returns
    -------
    tuple[pd.DataFrame | None, list[str], list[str]]
        ``(X, errors, warnings)`` where *X* is the cleaned numeric
        DataFrame ready for prediction (or ``None`` when *errors* is
        non-empty).
    """
    errors: list[str] = []
    warnings: list[str] = []

    # 0 – empty file
    if len(df) == 0:
        errors.append("Uploaded CSV contains no data rows.")
        return None, errors, warnings

    # 1 – missing columns
    missing = [f for f in features if f not in df.columns]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = f" … and {len(missing) - 10} more" if len(missing) > 10 else ""
        errors.append(
            f"Missing {len(missing)} required feature(s): {preview}{suffix}"
        )
        return None, errors, warnings

    raw = df[features].copy()

    # 2 – coerce to numeric
    X = raw.apply(pd.to_numeric, errors="coerce")

    # 3 – non-numeric values (present in raw but became NaN after coercion)
    coercion_nans = X.isna() & raw.notna()
    non_numeric_count = int(coercion_nans.sum().sum())
    if non_numeric_count > 0:
        bad_cols = coercion_nans.any()
        col_names = bad_cols[bad_cols].index.tolist()[:5]
        errors.append(
            f"{non_numeric_count} non-numeric value(s) in column(s): "
            f"{', '.join(col_names)}"
        )

    # 4 – original NaN values
    original_nan_count = int(raw.isna().sum().sum())
    if original_nan_count > 0:
        errors.append(
            f"{original_nan_count} missing (NaN) value(s) in input data."
        )

    # 5 – infinity
    X_temp = X.fillna(0)  # fill NaN temporarily so isinf works on all cells
    inf_count = int(np.isinf(X_temp.values).sum())
    if inf_count > 0:
        errors.append(
            f"{inf_count} infinite value(s) detected. "
            "Replace ±Inf before uploading."
        )

    # replace inf for downstream use
    X = X.replace([np.inf, -np.inf], np.nan)

    if errors:
        return None, errors, warnings

    # 6 – non-blocking warnings
    neg_count = int((X < 0).sum().sum())
    if neg_count > 0:
        warnings.append(
            f"{neg_count} negative value(s) found. "
            "Verify input matches the cleaned CICIDS2017 format."
        )

    return X, errors, warnings


# ── Prediction ──────────────────────────────────────────────


def predict(model, X: pd.DataFrame, classes: list):
    """Run model predictions on validated data.

    Parameters
    ----------
    model
        Trained scikit-learn estimator (e.g. RandomForestClassifier).
    X : pd.DataFrame
        Validated numeric DataFrame with the correct feature columns.
    classes : list[str]
        Ordered list of class label strings.

    Returns
    -------
    tuple[list[str], np.ndarray | None]
        ``(labels, confidence)`` — *labels* are predicted class names,
        *confidence* is the max predicted probability per sample (or
        ``None`` if the model does not support ``predict_proba``).
    """
    raw_preds = model.predict(X)
    labels = [classes[int(i)] for i in raw_preds]

    confidence = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        confidence = proba.max(axis=1)

    return labels, confidence
