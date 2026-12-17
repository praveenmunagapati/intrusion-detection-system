"""Stage 5: release gate + MLflow model registry.

Promotes the model to @champion only if accuracy, macro-F1, Brier calibration,
and margin relative to the Random Forest baseline pass params.yaml thresholds.
"""
import json
import sys

import mlflow
import yaml
from mlflow import MlflowClient

from src.tracking import setup_mlflow

MODEL_NAME = "cloud-ids-fusion"


def main():
    gate = yaml.safe_load(open("params.yaml"))["gate"]
    ev = json.load(open("metrics/eval.json"))
    base = json.load(open("metrics/baseline.json"))
    cfg = json.load(open("models/config.json"))

    checks = {
        f"accuracy {ev['accuracy']:.4f} >= floor {gate['min_accuracy']}":
            ev["accuracy"] >= gate["min_accuracy"],
        f"macro_f1 {ev['macro_f1']:.4f} >= floor {gate['min_macro_f1']}":
            ev["macro_f1"] >= gate["min_macro_f1"],
        f"accuracy {ev['accuracy']:.4f} >= baseline {base['accuracy']:.4f} - {gate['max_gap_to_baseline']}":
            ev["accuracy"] >= base["accuracy"] - gate["max_gap_to_baseline"],
        f"brier {ev['brier_score']:.4f} <= max {gate['max_brier_score']}":
            ev["brier_score"] <= gate["max_brier_score"],
    }
    for name, ok in checks.items():
        print(("PASS " if ok else "FAIL ") + name)
    passed = all(checks.values())
    json.dump({"passed": passed, "checks": checks}, open("metrics/gate.json", "w"), indent=2)
    if not passed:
        sys.exit(1)

    if gate.get("register", True):
        setup_mlflow()
        run_id = cfg["mlflow_run_id"]
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics({
                f"eval_{k}": v for k, v in ev.items() if isinstance(v, (int, float))
            })
        mv = mlflow.register_model(cfg["mlflow_model_uri"], MODEL_NAME)
        MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", mv.version)
        print(f"registered {MODEL_NAME} v{mv.version} as @champion")


if __name__ == "__main__":
    main()
