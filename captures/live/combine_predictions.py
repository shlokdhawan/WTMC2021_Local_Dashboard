
from pathlib import Path
import sys

import pandas as pd

root = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path.cwd() / "captures" / "live" / "predictions"
)

trees = pd.read_csv(root / "tree_predictions.csv")
dnn = pd.read_csv(root / "dnn_predictions.csv")

if len(trees) != len(dnn):
    raise RuntimeError("Tree and DNN prediction row counts differ.")

if "dnn_prediction" not in dnn.columns:
    raise RuntimeError("DNN prediction column is missing.")

report = trees.copy()
report["dnn_prediction"] = dnn["dnn_prediction"].to_numpy()
report["dnn_confidence"] = dnn["dnn_confidence"].to_numpy()

report["all_models_agree"] = (
    (report["random_forest_prediction"] == report["decision_tree_prediction"])
    & (report["decision_tree_prediction"] == report["dnn_prediction"])
)

report["interpretation"] = "EXPERIMENTAL - not a confirmed detection"

out = root / "combined_live_predictions.csv"
report.to_csv(out, index=False)

print("Flows:", len(report))
print("All models agree:", int(report["all_models_agree"].sum()))
print("Models disagree:", int((~report["all_models_agree"]).sum()))
print("Saved:", out.resolve())
