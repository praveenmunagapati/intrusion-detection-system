"""Stage 4: evaluate the saved Two-Stage Generative-AI Fusion IDS on the held-out test set."""
import json
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

from src.metrics_utils import compute_all_metrics
from src.predictor import Predictor


def main():
    test = pd.read_csv("data/prepared/test.csv")
    meta = json.load(open("data/prepared/meta.json"))
    p = Predictor()

    t0 = time.time()
    out = p.predict_batch(test)
    ms_per_sample = (time.time() - t0) * 1000.0 / len(test)

    y_true = test["label"].tolist()
    y_pred = out["predicted_labels"]
    probs = out["probs"]

    m = compute_all_metrics(y_true, y_pred, probs, p.labels, meta["normal_label"])
    m["ms_per_sample"] = float(ms_per_sample)
    m["n_test"] = int(len(test))
    m["T1"] = p.t1
    m["T2"] = p.t2
    m["tau_1"] = p.tau1

    Path("metrics").mkdir(exist_ok=True)
    json.dump(m, open("metrics/eval.json", "w"), indent=2)
    report = classification_report(y_true, y_pred, labels=p.labels, digits=4, zero_division=0)
    Path("metrics/per_class.txt").write_text(report)
    print(json.dumps(m, indent=2))
    print(report)


if __name__ == "__main__":
    main()
