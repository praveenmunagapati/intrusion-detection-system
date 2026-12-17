import os

import mlflow

EXPERIMENT = "cloud-ids-fusion"


def setup_mlflow():
    # A local SQLite file keeps runs AND the model registry with no server to run.
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
