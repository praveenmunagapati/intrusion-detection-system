"""Compare live traffic (logs/predictions.jsonl) with the held-out test set via Evidently."""
import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.predictor import Predictor

COLS = ["attack_probability", "confidence", "sbytes", "rate", "smean", "prediction"]


def reference_frame(model_dir: str = "models", max_rows: int = 5000) -> pd.DataFrame:
    test = pd.read_csv("data/prepared/test.csv")
    if max_rows > 0 and len(test) > max_rows:
        test = test.sample(n=max_rows, random_state=42)
    p = Predictor(model_dir)
    out = p.predict_batch(test)
    probs = out["probs"]
    sbytes = test["sbytes"] if "sbytes" in test.columns else test.get("src_bytes", pd.Series(0.0, index=test.index))
    rate = test["rate"] if "rate" in test.columns else test.get("count", pd.Series(0.0, index=test.index))
    smean = test["smean"] if "smean" in test.columns else test.get("dst_bytes", pd.Series(0.0, index=test.index))
    return pd.DataFrame({
        "attack_probability": out["p1_attack"].round(4),
        "confidence": probs.max(axis=1).round(4),
        "sbytes": pd.to_numeric(sbytes, errors="coerce").fillna(0.0),
        "rate": pd.to_numeric(rate, errors="coerce").fillna(0.0),
        "smean": pd.to_numeric(smean, errors="coerce").fillna(0.0),
        "prediction": out["predicted_labels"],
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default="logs/predictions.jsonl")
    ap.add_argument("--tail", type=int, default=0, help="only the last N predictions")
    ap.add_argument("--fail-on-drift", action="store_true", help="exit 1 if dataset drift is detected")
    args = ap.parse_args()

    current = pd.DataFrame([json.loads(line) for line in open(args.log)])[COLS]
    if args.tail:
        current = current.tail(args.tail)
    reference = reference_frame()[COLS]

    snapshot = Report([DataDriftPreset()]).run(current_data=current, reference_data=reference)
    Path("reports").mkdir(exist_ok=True)
    snapshot.save_html("reports/drift.html")
    print(f"compared {len(current)} live predictions with {len(reference)} reference rows")
    drifted = None
    for m in snapshot.dict()["metrics"]:
        name, value = str(m.get("metric_name")), m.get("value")
        if name.startswith("DriftedColumnsCount"):
            drifted = value
            print(f"drifted columns: {int(value['count'])} of {len(COLS)} (share {value['share']:.2f})")
        elif name.startswith("ValueDrift"):
            col_name = name.split("column=")[1].split(",")[0]
            print(f"  {col_name:<18} p-value {value:.4f}" + ("  DRIFT" if value < 0.05 else ""))
    print("wrote reports/drift.html")
    if args.fail_on_drift and drifted and drifted["share"] >= 0.5:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
