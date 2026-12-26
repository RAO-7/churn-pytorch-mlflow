"""tune.py  |  Owners: Rao Abdullah and Asjad  |  Deadline: Sun 27 Dec, 4:00 PM

Optuna study (20 to 30 trials). Search: learning rate, hidden_size, num_layers,
dropout, batch_size. Objective = best validation ROC-AUC (NEVER the test set).
Each trial is one MLflow run (use tracking.start_run).
At the end: retrain with the best parameters, save the model to models/best_model.pt
and register it in MLflow.
"""
import optuna


def objective(trial):
    raise NotImplementedError("TODO (Rao and Asjad)")


if __name__ == "__main__":
    raise NotImplementedError("TODO (Rao and Asjad)")
