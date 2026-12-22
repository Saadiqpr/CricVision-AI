"""Transformer encoder trajectory model with inspectable attention weights."""

from __future__ import annotations

import math

import torch
from torch import nn

from src.models.common import TrajectorySequenceModel


class TransformerEncoderBlock(nn.Module):
    """Encoder block that returns per-head self-attention weights."""

    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.self_attention = nn.MultiheadAttention(
            embedding_dim,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, embedding_dim),
        )
        self.feedforward_dropout = nn.Dropout(dropout)
        self.feedforward_norm = nn.LayerNorm(embedding_dim)

    def forward(
        self,
        sequence: torch.Tensor,
        key_padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attention_output, attention_weights = self.self_attention(
            sequence,
            sequence,
            sequence,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        sequence = self.attention_norm(
            sequence + self.attention_dropout(attention_output)
        )
        feedforward_output = self.feedforward(sequence)
        sequence = self.feedforward_norm(
            sequence + self.feedforward_dropout(feedforward_output)
        )
        return sequence, attention_weights


class TransformerModel(TrajectorySequenceModel):
    """Encode the observed frames and project five future positions."""

    def __init__(
        self,
        input_embedding_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        feedforward_dim: int = 128,
        dropout: float = 0.1,
        prediction_length: int = 5,
        max_sequence_length: int = 512,
    ) -> None:
        if input_embedding_dim < 1 or num_heads < 1:
            raise ValueError("input_embedding_dim and num_heads must be positive")
        if input_embedding_dim % num_heads != 0:
            raise ValueError("input_embedding_dim must be divisible by num_heads")
        if feedforward_dim < 1 or max_sequence_length < 1:
            raise ValueError("feedforward_dim and max_sequence_length must be positive")
        super().__init__(
            hidden_size=input_embedding_dim,
            num_layers=num_layers,
            dropout=dropout,
            prediction_length=prediction_length,
        )
        self.input_embedding_dim = input_embedding_dim
        self.num_heads = num_heads
        self.feedforward_dim = feedforward_dim
        self.max_sequence_length = max_sequence_length
        self.input_projection = nn.Linear(self.input_size, input_embedding_dim)
        self.encoder_layers = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    input_embedding_dim,
                    num_heads,
                    feedforward_dim,
                    dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self._attention_weights: torch.Tensor | None = None
        self.register_buffer(
            "positional_encoding",
            self._make_positional_encoding(max_sequence_length, input_embedding_dim),
            persistent=False,
        )

    @staticmethod
    def _make_positional_encoding(
        max_sequence_length: int,
        embedding_dim: int,
    ) -> torch.Tensor:
        positions = torch.arange(max_sequence_length, dtype=torch.float32).unsqueeze(1)
        scales = torch.exp(
            torch.arange(0, embedding_dim, 2, dtype=torch.float32)
            * (-math.log(10_000.0) / embedding_dim)
        )
        encoding = torch.zeros(max_sequence_length, embedding_dim)
        encoding[:, 0::2] = torch.sin(positions * scales)
        encoding[:, 1::2] = torch.cos(
            positions * scales[: encoding[:, 1::2].shape[1]]
        )
        return encoding.unsqueeze(0)

    @property
    def attention_weights(self) -> torch.Tensor | None:
        """Return weights shaped (layers, batch, heads, query, key)."""
        return self._attention_weights

    def get_config(self) -> dict[str, int | float]:
        """Return constructor options for checkpoint reconstruction."""
        return {
            "input_embedding_dim": self.input_embedding_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "feedforward_dim": self.feedforward_dim,
            "dropout": self.dropout,
            "prediction_length": self.prediction_length,
            "max_sequence_length": self.max_sequence_length,
        }

    def forward(
        self,
        coordinates: torch.Tensor,
        visibility_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        visibility_mask = self._prepare_visibility_mask(coordinates, visibility_mask)
        features = self._prepare_features(coordinates, visibility_mask)
        sequence_length = features.shape[1]
        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"input has {sequence_length} frames; positional encoding supports "
                f"at most {self.max_sequence_length}"
            )

        safe_mask = visibility_mask.clone()
        empty_rows = ~safe_mask.any(dim=1)
        safe_mask[empty_rows, 0] = True
        key_padding_mask = ~safe_mask
        encoded = self.input_projection(features)
        encoded = encoded + self.positional_encoding[:, :sequence_length].to(
            dtype=encoded.dtype
        )
        attention_weights = []
        for layer in self.encoder_layers:
            encoded, weights = layer(encoded, key_padding_mask)
            attention_weights.append(weights)
        self._attention_weights = torch.stack(attention_weights).detach()

        pooling_weights = safe_mask.to(dtype=encoded.dtype).unsqueeze(-1)
        pooled = (encoded * pooling_weights).sum(dim=1) / pooling_weights.sum(dim=1)
        return self._project_prediction(pooled)
