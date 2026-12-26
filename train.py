"""train.py  |  Owner: Asjad  |  Deadline: Sat 26 Dec, 9:00 PM

Interface:
    evaluate(model, loader) -> dict with keys: loss, roc_auc, f1
    train_model(model, train_loader, val_loader, lr=1e-3, epochs=30)
        -> (history, best_val_auc)
        history = list of dicts: {"epoch", "train_loss", "val_loss", "val_roc_auc", "val_f1"}

Use BCEWithLogitsLoss and the Adam optimizer. Keep the best model weights (by val ROC-AUC).
Test it first on dummy tensors, then with data.get_loaders().
"""
import torch


def evaluate(model, loader):
    raise NotImplementedError("TODO (Asjad)")


def train_model(model, train_loader, val_loader, lr=1e-3, epochs=30):
    raise NotImplementedError("TODO (Asjad)")
