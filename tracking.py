"""tracking.py  |  Owner: Rao Abdullah  |  Deadline: Sat 26 Dec, 9:00 PM

Interface:
    start_run(run_name, params) -> context manager (an MLflow run that logs the params)
    log_history(history)        -> logs train_loss, val_loss, val_roc_auc, val_f1 per epoch
    log_final(model, metrics)   -> logs final metrics and the model (mlflow.pytorch.log_model)
Experiment name: "churn-pytorch". Use the default local ./mlruns folder.
"""
import mlflow

EXPERIMENT_NAME = "churn-pytorch"


def start_run(run_name, params):
    raise NotImplementedError("TODO (Rao)")


def log_history(history):
    raise NotImplementedError("TODO (Rao)")


def log_final(model, metrics):
    raise NotImplementedError("TODO (Rao)")
