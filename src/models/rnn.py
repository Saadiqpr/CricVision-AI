"""Vanilla recurrent neural network for trajectory prediction."""

from __future__ import annotations

import torch
from torch import nn

from src.models.common import TrajectorySequenceModel


class RNNModel(TrajectorySequenceModel):
    """Predict future normalized coordinates from masked observations."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        prediction_length: int = 5,
    ) -> None:
        super().__init__(
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            prediction_length=prediction_length,
        )
        self.recurrent = nn.RNN(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

    def forward(
        self,
        coordinates: torch.Tensor,
        visibility_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = self._prepare_features(coordinates, visibility_mask)
        _, hidden = self.recurrent(features)
        return self._project_prediction(hidden[-1])
