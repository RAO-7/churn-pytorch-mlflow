"""Local MLflow experiment tracking and final model logging."""
from contextlib import contextmanager
from pathlib import Path

import mlflow
import mlflow.pytorch
import numpy as np

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "mlruns"
EXPERIMENT_NAME = "churn-pytorch"
MODEL_NAME = "churn-pytorch-model"


def setup_tracking():
    # A local SQLite backend supports Model Registry; logs/artifacts stay in mlruns.
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(RUNS_DIR / 'tracking.db').as_posix()}")
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        mlflow.create_experiment(
            EXPERIMENT_NAME, artifact_location=(RUNS_DIR / "artifacts").as_uri()
        )
    mlflow.set_experiment(EXPERIMENT_NAME)


@contextmanager
def start_run(run_name, params):
    setup_tracking()
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        yield run


def log_history(history):
    for row in history:
        metrics = {key: float(row[key]) for key in
                   ["train_loss", "val_loss", "val_roc_auc", "val_f1"]}
        mlflow.log_metrics(metrics, step=int(row["epoch"]))


def log_final(model, metrics):
    mlflow.log_metrics({key: float(value) for key, value in metrics.items()})
    model = model.to("cpu").eval()
    input_dim = model.network[0].in_features
    return mlflow.pytorch.log_model(
        model, name="model", registered_model_name=MODEL_NAME,
        code_paths=[str(ROOT / "model.py")],
        input_example=np.zeros((1, input_dim), dtype=np.float32),
    )
