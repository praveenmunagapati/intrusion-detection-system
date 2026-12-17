"""Stage the @champion model + serving code into one folder that any Docker host can build.

Only a model that passed the release gate has the champion alias, so only gated models ship.
"""
import shutil
from pathlib import Path

import mlflow

from src.tracking import setup_mlflow

MODEL_NAME = "cloud-ids-fusion"
SERVE_SRC = ["__init__.py", "features.py", "predictor.py"]


def stage(dest: Path, alias: str = "champion") -> Path:
    setup_mlflow()
    if dest.exists():
        shutil.rmtree(dest)
    (dest / "src").mkdir(parents=True)
    local = Path(mlflow.artifacts.download_artifacts(f"models:/{MODEL_NAME}@{alias}"))
    shutil.copytree(local / "artifacts" / "models", dest / "models", ignore=shutil.ignore_patterns("*.pt"))
    for f in SERVE_SRC:
        shutil.copy(Path("src") / f, dest / "src" / f)
    shutil.copytree("app", dest / "app", ignore=shutil.ignore_patterns("__pycache__"))
    for f in ["Dockerfile", "requirements-serve.txt"]:
        shutil.copy(f, dest / f)
    return dest
