import csv
import sys
import warnings
from pathlib import Path

import numpy as np
import joblib
import tensorflow as tf

warnings.filterwarnings("ignore", category=UserWarning)

root = Path.cwd()
model_dir = Path.home() / "Downloads" / "results"
live_dir = root / "captures" / "live"

out_dir = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else live_dir / "predictions"
)
out_dir.mkdir(parents=True, exist_ok=True)

feature_file = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else out_dir / "live_model_features.csv"
)
model_file = model_dir / "dnn_v2_model.keras"
scaler_file = model_dir / "scaler_v2.pkl"
encoder_file = model_dir / "label_encoder_v2.pkl"

# Load the same ordered 54-feature matrix used by the tree models.
X = np.loadtxt(feature_file, delimiter=",", skiprows=1)
X = np.atleast_2d(X)

scaler = joblib.load(scaler_file)
encoder = joblib.load(encoder_file)
model = tf.keras.models.load_model(model_file)

if X.shape[1] != scaler.n_features_in_:
    raise RuntimeError(f"Expected {scaler.n_features_in_} features, got {X.shape[1]}")

if X.shape[1] != model.input_shape[-1]:
    raise RuntimeError("Feature count does not match DNN input.")

if model.output_shape[-1] != len(encoder.classes_):
    raise RuntimeError("DNN output count does not match label encoder.")

X_scaled = scaler.transform(X)
probabilities = model.predict(X_scaled, verbose=0)
predicted_ids = probabilities.argmax(axis=1)
predicted_labels = encoder.inverse_transform(predicted_ids)
confidence = probabilities.max(axis=1)

output = out_dir / "dnn_predictions.csv"
with output.open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["flow_index", "dnn_prediction", "dnn_confidence", "validation_status"])
    for i, (label, score) in enumerate(zip(predicted_labels, confidence)):
        writer.writerow([
            i,
            label,
            float(score),
            "EXPERIMENTAL - live feature equivalence unverified"
        ])

print("Flows scored:", len(predicted_labels))
print("Features per flow:", X.shape[1])
print("\nDNN predictions:")
for label, count in zip(*np.unique(predicted_labels, return_counts=True)):
    print(f"{label}: {count}")
print("\nSaved:", output)