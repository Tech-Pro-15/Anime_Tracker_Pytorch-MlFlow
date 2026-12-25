"""PyTorch neural network used for anime rating regression."""
from typing import List

import torch
from torch import nn


class AnimeRatingNet(nn.Module):
    """A small feed-forward network for predicting a rating from numeric features."""

    def __init__(self, input_size: int, hidden_size: int = 64) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size // 2 if hidden_size >= 2 else 1),
            nn.ReLU(),
            nn.Linear(hidden_size // 2 if hidden_size >= 2 else 1, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)
