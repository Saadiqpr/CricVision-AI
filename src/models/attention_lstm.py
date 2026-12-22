"""LSTM trajectory model with additive temporal attention."""

from __future__ import annotations

import torch
from torch import nn

from src.models.common import TrajectorySequenceModel


class AttentionLSTMModel(TrajectorySequenceModel):
    """Attend over visible input frames before predicting future positions."""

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
        self.recurrent = nn.LSTM(
            input_size=self.input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.key_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.query_projection = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attention_score = nn.Linear(hidden_size, 1, bias=False)
        self.context_projection = nn.Linear(hidden_size * 2, hidden_size)
        self._attention_weights: torch.Tensor | None = None

    @property
    def attention_weights(self) -> torch.Tensor | None:
        """Return the latest batch of temporal weights, shaped (batch, time)."""
        return self._attention_weights

    def forward(
        self,
        coordinates: torch.Tensor,
        visibility_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        visibility_mask = self._prepare_visibility_mask(coordinates, visibility_mask)
        features = self._prepare_features(coordinates, visibility_mask)
        recurrent_outputs, (hidden, _) = self.recurrent(features)
        query = hidden[-1].unsqueeze(1)
        scores = self.attention_score(
            torch.tanh(
                self.key_projection(recurrent_outputs)
                + self.query_projection(query)
            )
        ).squeeze(-1)

        safe_mask = visibility_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        safe_mask[empty_rows, 0] = True
        scores = scores.masked_fill(~safe_mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        context = torch.bmm(weights.unsqueeze(1), recurrent_outputs).squeeze(1)
        self._attention_weights = weights.detach()

        combined = torch.tanh(
            self.context_projection(torch.cat((hidden[-1], context), dim=-1))
        )
        return self._project_prediction(combined)
