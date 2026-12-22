"""Shared sequence-model components for trajectory prediction."""

from __future__ import annotations

import torch
from torch import nn


class TrajectorySequenceModel(nn.Module):
    """Shared masked-input handling and multi-step coordinate projection."""

    def __init__(
        self,
        *,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        prediction_length: int = 5,
    ) -> None:
        super().__init__()
        if hidden_size < 1 or num_layers < 1 or prediction_length < 1:
            raise ValueError("hidden_size, num_layers, and prediction_length must be positive")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.prediction_length = prediction_length
        self.input_size = 3
        self.output_projection = nn.Linear(hidden_size, prediction_length * 2)

    def _prepare_features(
        self,
        coordinates: torch.Tensor,
        visibility_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        visibility_mask = self._prepare_visibility_mask(coordinates, visibility_mask)
        if not torch.isfinite(coordinates[visibility_mask]).all():
            raise ValueError("visible input coordinates must be finite")
        mask_features = visibility_mask.to(dtype=coordinates.dtype).unsqueeze(-1)
        masked_coordinates = torch.where(
            visibility_mask.unsqueeze(-1),
            coordinates,
            torch.zeros_like(coordinates),
        )
        return torch.cat((masked_coordinates, mask_features), dim=-1)

    def _prepare_visibility_mask(
        self,
        coordinates: torch.Tensor,
        visibility_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if coordinates.ndim != 3 or coordinates.shape[-1] != 2:
            raise ValueError("coordinates must have shape (batch, time, 2)")
        if coordinates.shape[1] < 1:
            raise ValueError("coordinate sequences must contain at least one frame")
        if visibility_mask is None:
            visibility_mask = torch.ones(
                coordinates.shape[:2],
                dtype=torch.bool,
                device=coordinates.device,
            )
        else:
            if visibility_mask.shape != coordinates.shape[:2]:
                raise ValueError("visibility_mask must match the batch and time dimensions")
            visibility_mask = visibility_mask.to(device=coordinates.device, dtype=torch.bool)
        return visibility_mask

    def _project_prediction(self, final_state: torch.Tensor) -> torch.Tensor:
        batch_size = final_state.shape[0]
        return self.output_projection(final_state).reshape(
            batch_size,
            self.prediction_length,
            2,
        )

    def get_config(self) -> dict[str, int | float]:
        """Return constructor options for checkpoint reconstruction."""
        return {
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "prediction_length": self.prediction_length,
        }
