import joblib
from pathlib import Path

X, y = joblib.load(Path.home() / "Downloads" / "results" / "train_v2_split.pkl")
cols = ["Flow Duration", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean"]

bad = X[cols].lt(0).any(axis=1)
print("Rows with at least one negative value:", int(bad.sum()))
print(X.loc[bad, cols].head(10).to_string())
