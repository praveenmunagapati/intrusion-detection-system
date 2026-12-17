"""Stage 2: Random Forest baseline on the tabular IDS features (paper Tables 3 & 10)."""
import json
import time
from pathlib import Path

import mlflow
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier

from src.features import TabularFeaturizer
from src.metrics_utils import compute_all_metrics
from src.tracking import setup_mlflow


def main():
    params = yaml.safe_load(open("params.yaml"))
    seed = int(params["train"]["seed"])
    meta = json.load(open("data/prepared/meta.json"))
    train = pd.read_csv("data/prepared/train.csv")
    test = pd.read_csv("data/prepared/test.csv")

    feat = TabularFeaturizer.fit(train, meta["numeric_cols"], meta["categorical_cols"])
    x_tr = feat.transform_all_df(train)
    x_te = feat.transform_all_df(test)
    labels = sorted(meta["labels"])

    setup_mlflow()
    with mlflow.start_run(run_name="baseline-random-forest"):
        t0 = time.time()
        clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=26,
            n_jobs=-1,
            random_state=seed,
        )
        clf.fit(x_tr, train["label"])
        pred = clf.predict(x_te)
        raw_probs = clf.predict_proba(x_te)
        # Align probability columns with sorted `labels`
        clf_idx = {lab: i for i, lab in enumerate(clf.classes_)}
        probs = raw_probs[:, [clf_idx[lab] for lab in labels]]

        m = compute_all_metrics(test["label"].tolist(), pred.tolist(), probs, labels, meta["normal_label"])
        m["train_seconds"] = time.time() - t0
        mlflow.log_params({"model": "random_forest", "n_estimators": 100, "data_source": meta["data_source"]})
        mlflow.log_metrics({k: v for k, v in m.items() if isinstance(v, (int, float))})

    Path("metrics").mkdir(exist_ok=True)
    json.dump(m, open("metrics/baseline.json", "w"), indent=2)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
