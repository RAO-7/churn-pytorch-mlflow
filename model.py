"""model.py  |  Owner: Asjad  |  Deadline: Sat 26 Dec, 9:00 PM

Interface:
    ChurnNet(input_dim, hidden_size=64, num_layers=2, dropout=0.2)
    forward(x) returns raw logits of shape (batch, 1)
"""
import torch.nn as nn


class ChurnNet(nn.Module):
    def __init__(self, input_dim, hidden_size=64, num_layers=2, dropout=0.2):
        super().__init__()
        raise NotImplementedError("TODO (Asjad)")

    def forward(self, x):
        raise NotImplementedError("TODO (Asjad)")
