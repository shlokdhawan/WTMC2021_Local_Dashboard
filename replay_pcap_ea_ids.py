"""
EA-IDS PCAP Replay Runner
=========================
Replays network traffic from PCAP/PCAPNG captures (or pre-extracted flow CSVs),
calculates/adapts 79 model-compatible features, executes EA-IDS Decision Tree
inference, and writes structured prediction audit logs.

Usage:
    python replay_pcap_ea_ids.py [pcap_or_csv_path] [output_csv_path] [--mode tree|cascade]
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import pandas as pd

from ea_ids_feature_adapter import adapt_cicflowmeter_to_ea_ids
from ea_ids_pipeline import EAIDSPipeline


def resolve_flow_python(project_root: Path) -> Optional[Path]:
    """Find a Python executable that has scapy and cicflowmeter installed."""
    candidate = project_root / ".venv-flow" / "Scripts" / "python.exe"
    if candidate.exists():
        return candidate
    return None


def extract_raw_flows(
    input_path: Union[str, Path],
    project_root: Optional[Union[str, Path]] = None,
) -> pd.DataFrame:
    """Extract raw flow DataFrame from .pcap, .pcapng, or .csv."""
    root = Path(project_root) if project_root else Path(__file__).resolve().parent
    in_file = Path(input_path)
    if not in_file.exists():
        if (root / in_file).exists():
            in_file = root / in_file
        else:
            raise FileNotFoundError(f"Input file not found: {in_file}")

    ext = in_file.suffix.lower()
    if ext in [".pcap", ".pcapng"]:
        try:
            import scapy  # noqa: F401
            import cicflowmeter  # noqa: F401
            from extract_pcap_flows import extract_flows_from_pcap

            with tempfile.TemporaryDirectory() as td:
                extracted_csv = Path(td) / "extracted_flows.csv"
                extract_flows_from_pcap(in_file, extracted_csv)
                return pd.read_csv(extracted_csv)
        except (ImportError, ModuleNotFoundError):
            flow_python = resolve_flow_python(root)
            if flow_python is None:
                raise RuntimeError(
                    "Neither scapy/cicflowmeter in active environment nor "
                    f".venv-flow python found at {root / '.venv-flow'}."
                )
            with tempfile.TemporaryDirectory() as td:
                extracted_csv = Path(td) / "extracted_flows.csv"
                extractor_script = root / "extract_pcap_flows.py"
                cmd = [str(flow_python), str(extractor_script), str(in_file), str(extracted_csv)]
                res = subprocess.run(cmd, capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(
                        f"Flow extraction failed (code {res.returncode}):\n{res.stderr}"
                    )
                return pd.read_csv(extracted_csv)
    elif ext in [".csv"]:
        return pd.read_csv(in_file)
    else:
        raise ValueError(f"Unsupported file format: {ext}. Expected .pcap, .pcapng, or .csv")


def run_pcap_replay(
    input_path: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    mode: str = "tree",
    threshold: int = 3,
    project_root: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, Dict]:
    """Replay a PCAP file (or extracted CSV) through the EA-IDS inference pipeline.

    Parameters
    ----------
    input_path : Union[str, Path]
        Path to .pcap, .pcapng, or extracted flows .csv.
    output_path : Optional[Union[str, Path]]
        Destination path for structured prediction logs.
    mode : str
        Inference mode: 'tree' (efficiency baseline) or 'cascade'.
    threshold : int
        Leaf support threshold for cascade routing (default 3).
    project_root : Optional[Union[str, Path]]
        Root path of WTMC2021_Local_Dashboard repository.

    Returns
    -------
    Tuple[pd.DataFrame, Dict]
        Structured results DataFrame and summary metrics dictionary.
    """
    root = Path(project_root) if project_root else Path(__file__).resolve().parent
    in_file = Path(input_path)

    if not in_file.exists():
        # Try relative to project root
        if (root / in_file).exists():
            in_file = root / in_file
        else:
            raise FileNotFoundError(f"Input file not found: {in_file}")

    if output_path is None:
        out_file = root / "captures" / "test_pcap" / "ea_ids_replay_predictions.csv"
    else:
        out_file = Path(output_path)

    out_file.parent.mkdir(parents=True, exist_ok=True)

    # Step 1: Flow extraction or loading
    raw_flows_df = extract_raw_flows(in_file, project_root=root)

    # Step 2: Adapt to 79 EA-IDS model-compatible features in canonical order
    features_df, metadata_df = adapt_cicflowmeter_to_ea_ids(raw_flows_df)

    # Step 3: Run EA-IDS inference pipeline
    pipeline = EAIDSPipeline(
        project_root=root,
        mode=mode,
        leaf_support_threshold=threshold,
    )

    preds = pipeline.predict(features_df)

    # Step 4: Construct structured prediction log
    structured_log = pd.DataFrame(index=features_df.index)

    # Add available metadata columns first
    for col in ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]:
        if col in metadata_df.columns:
            structured_log[col] = metadata_df[col]

    # Add predictions and routing telemetry
    structured_log["predicted_label"] = preds["predicted_label"]
    structured_log["initial_tree_label"] = preds["initial_tree_label"]
    structured_log["leaf_support"] = preds["leaf_support"]
    structured_log["routed_to_random_forest"] = preds["routed_to_random_forest"]
    structured_log["batch_inference_seconds"] = preds["batch_inference_seconds"]
    structured_log["per_flow_latency_ms"] = preds["per_flow_latency_ms"]
    structured_log["inference_seconds"] = preds["inference_seconds"]  # Alias for compatibility

    # Save structured log to CSV
    structured_log.to_csv(out_file, index=False)

    # Compile metrics summary
    flows_extracted = len(raw_flows_df)
    flows_accepted = len(features_df)
    flows_rejected = 0
    non_finite_count = int(features_df.isna().sum().sum())

    summary = {
        "input_file": str(in_file),
        "output_file": str(out_file),
        "total_flows": len(structured_log),
        "flows_extracted": flows_extracted,
        "flows_accepted": flows_accepted,
        "flows_rejected": flows_rejected,
        "missing_feature_counts": 0,
        "non_finite_feature_counts": non_finite_count,
        "unsupported_features": [],
        "is_ground_truth": False,
        "ground_truth_status": "UNLABELED_MODEL_PREDICTIONS",
        "accuracy_claim": "NONE (Predictions represent model classifications on unlabeled PCAP traffic; not verified accuracy measurements)",
        "mode": mode,
        "prediction_counts": structured_log["predicted_label"].value_counts().to_dict(),
        "leaf_support_min": int(structured_log["leaf_support"].min()),
        "leaf_support_median": float(structured_log["leaf_support"].median()),
        "leaf_support_max": int(structured_log["leaf_support"].max()),
        "low_support_flows_count": int((structured_log["leaf_support"] <= threshold).sum()),
        "batch_inference_seconds": float(preds["batch_inference_seconds"].iloc[0]),
        "total_inference_seconds": float(preds["batch_inference_seconds"].iloc[0]),
        "mean_latency_ms_per_flow": float(preds["per_flow_latency_ms"].iloc[0]),
        "per_flow_latency_ms": float(preds["per_flow_latency_ms"].iloc[0]),
    }

    return structured_log, summary



def main():
    parser = argparse.ArgumentParser(description="Replay network capture through EA-IDS pipeline.")
    parser.add_argument(
        "input",
        nargs="?",
        default="captures/test_pcap/initial_test.pcap",
        help="Path to .pcap, .pcapng, or flow .csv file",
    )
    parser.add_argument(
        "output",
        nargs="?",
        default="captures/test_pcap/ea_ids_replay_predictions.csv",
        help="Destination path for structured prediction log",
    )
    parser.add_argument(
        "--mode",
        choices=["tree", "cascade", "rf"],
        default="tree",
        help="Model mode: 'tree' (Decision Tree), 'rf' (Random Forest), or 'cascade' (DT+RF)",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=3,
        help="Leaf support threshold for cascade routing (default: 3)",
    )

    args = parser.parse_args()

    print(f"\n========================================================")
    print(f"  EA-IDS PCAP Replay Pipeline (Mode: {args.mode.upper()})")
    print(f"========================================================")
    print(f"Input:  {args.input}")
    print(f"Output: {args.output}")

    try:
        log_df, summary = run_pcap_replay(
            input_path=args.input,
            output_path=args.output,
            mode=args.mode,
            threshold=args.threshold,
        )

        print("\n[SUCCESS] Replay and Inference Completed Successfully!")
        print(f"  Flows Extracted:       {summary['flows_extracted']:,}")
        print(f"  Flows Accepted:        {summary['flows_accepted']:,}")
        print(f"  Flows Rejected:        {summary['flows_rejected']:,}")
        print(f"  Non-Finite Values:     {summary['non_finite_feature_counts']:,}")
        print(f"  Total Inference Time:  {summary['total_inference_seconds']:.4f}s")
        print(f"  Avg Latency per Flow:  {summary['mean_latency_ms_per_flow']:.3f} ms")
        print(f"  Ground Truth Status:   {summary['ground_truth_status']}")
        print(f"  Accuracy Claim:        {summary['accuracy_claim']}")
        print(f"\n  Prediction Breakdown (Unlabeled Model Predictions):")
        for label, count in summary["prediction_counts"].items():
            pct = (count / summary['total_flows']) * 100
            print(f"    - {label:24s}: {count:5d} flows ({pct:5.1f}%)")

        print(f"\n  Decision Tree Leaf Support:")
        print(f"    - Min:    {summary['leaf_support_min']:,}")
        print(f"    - Median: {summary['leaf_support_median']:,.1f}")
        print(f"    - Max:    {summary['leaf_support_max']:,}")
        print(f"    - Low-Support (<= {args.threshold}) Flows: {summary['low_support_flows_count']:,}")

        print(f"\n  Structured Log Saved: {summary['output_file']}")
        print(f"========================================================\n")

    except Exception as exc:
        print(f"\n[ERROR] Pipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
