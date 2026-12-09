"""Compact BiLSTM token classifier used for the offline KTP extraction baseline."""

from __future__ import annotations

import torch
from torch import nn


class KtpBiLstm(nn.Module):
    def __init__(self, feature_size: int, label_count: int, hidden_size: int = 96) -> None:
        super().__init__()
        self.encoder = nn.LSTM(feature_size, hidden_size, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(nn.Dropout(0.15), nn.Linear(hidden_size * 2, label_count))

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        encoded, _ = self.encoder(features)
        logits = self.classifier(encoded)
        positions = torch.arange(features.shape[1], device=features.device).unsqueeze(0)
        valid = positions < lengths.to(features.device).unsqueeze(1)
        return logits.masked_fill(~valid.unsqueeze(-1), 0.0)
