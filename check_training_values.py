import joblib
import numpy as np
from pathlib import Path

X, y = joblib.load(Path.home() / "Downloads" / "results" / "train_v2_split.pkl")
cols = ["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean"]

for col in cols:
    a = X[col].to_numpy(dtype=float)
    print(f"\n{col}")
    print("Negative:", int((a < 0).sum()))
    print("Positive infinity:", int(np.isposinf(a).sum()))
    print("Negative infinity:", int(np.isneginf(a).sum()))
    print("NaN:", int(np.isnan(a).sum()))
