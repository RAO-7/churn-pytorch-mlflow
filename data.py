"""data.py  |  Owner: Asjad  |  Deadline: Sat 26 Dec, 5:00 PM

Interface (do not change the names, others depend on them):
    get_loaders(batch_size=64) -> (train_loader, val_loader, input_dim)
    get_test_loader(batch_size=64) -> test_loader   # ONLY Asfand uses this, once

Rules:
- Clean: TotalCharges to numeric (blank -> 0), drop customerID, Churn Yes/No -> 1/0.
- Split: 80/20 train/test, stratify=y, random_state=42 (same as Project 2).
  Then split train into train/validation (e.g. 80/20, stratified).
- Preprocessing (median/most-frequent imputer, StandardScaler, OneHotEncoder) is fitted
  on the training part ONLY, then applied to validation and test.
- Return torch DataLoaders with float32 features and float32 targets.
"""
from pathlib import Path

DATA_FILE = Path(__file__).parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def get_loaders(batch_size=64):
    raise NotImplementedError("TODO (Asjad)")


def get_test_loader(batch_size=64):
    raise NotImplementedError("TODO (Asjad). Used only by Asfand, once.")
