
from datetime import datetime
from pathlib import Path
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[3]
MONITOR = PROJECT / "captures" / "live" / "monitoring"
PREDICTIONS = MONITOR / "predictions"

TSHARK = Path(r"C:\Program Files\Wireshark\tshark.exe")
FLOW_PYTHON = PROJECT / ".venv-flow" / "Scripts" / "python.exe"
TREE_PYTHON = Path.home() / "anaconda3" / "python.exe"
DNN_PYTHON = PROJECT / ".venv-dnn" / "Scripts" / "python.exe"

EXTRACTOR = PROJECT / "captures" / "live" / "extract_live_flows.py"
TREE_SCRIPT = PROJECT / "captures" / "live" / "predict_tree_models.py"
DNN_SCRIPT = PROJECT / "captures" / "live" / "predict_dnn.py"
COMBINE_SCRIPT = PROJECT / "captures" / "live" / "combine_predictions.py"

MONITOR.mkdir(parents=True, exist_ok=True)
PREDICTIONS.mkdir(parents=True, exist_ok=True)

def run(command):
    print("\nRUNNING:", " ".join(f'"{part}"' for part in map(str, command)))
    subprocess.run(command, cwd=PROJECT, check=True)

def main():
    required = [
        TSHARK, FLOW_PYTHON, TREE_PYTHON, DNN_PYTHON,
        EXTRACTOR, TREE_SCRIPT, DNN_SCRIPT, COMBINE_SCRIPT,
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    capture = MONITOR / f"capture_{stamp}.pcapng"
    flows = MONITOR / "live_flows_current.csv"

    print(f"Starting 10-second capture on Wi-Fi interface 4: {capture}")
    run([
        TSHARK, "-i", "4", "-a", "duration:10",
        "-w", capture,
    ])

    if not capture.exists() or capture.stat().st_size == 0:
        raise RuntimeError("Capture file is missing or empty.")

    run([FLOW_PYTHON, EXTRACTOR, capture, flows])

    if not flows.exists() or flows.stat().st_size == 0:
        raise RuntimeError("Flow extraction produced no output.")

    run([TREE_PYTHON, TREE_SCRIPT, flows, PREDICTIONS])

    feature_file = PREDICTIONS / "live_model_features.csv"
    if not feature_file.exists():
        raise RuntimeError("Tree-model feature matrix was not generated.")

    run([DNN_PYTHON, DNN_SCRIPT, feature_file, PREDICTIONS])
    run([TREE_PYTHON, COMBINE_SCRIPT, PREDICTIONS])

    report = PREDICTIONS / "combined_live_predictions.csv"
    if not report.exists():
        raise RuntimeError("Combined predictions report was not generated.")

    print("\nMONITORING CYCLE COMPLETE")
    print("Capture:", capture)
    print("Flows:", flows)
    print("Report:", report)
    print("All predictions remain experimental.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nMONITORING CYCLE FAILED: {exc}", file=sys.stderr)
        raise
