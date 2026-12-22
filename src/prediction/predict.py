"""Checkpoint loading and masked trajectory-prediction utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.models.attention_lstm import AttentionLSTMModel
from src.models.lstm import LSTMModel
from src.models.rnn import RNNModel
from src.models.transformer import TransformerModel


MODEL_CLASSES = {
    "AttentionLSTMModel": AttentionLSTMModel,
    "RNNModel": RNNModel,
    "LSTMModel": LSTMModel,
    "TransformerModel": TransformerModel,
}


def load_trained_model(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device | None = None,
) -> torch.nn.Module:
    """Reconstruct an allowed model architecture and load its best checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"model checkpoint does not exist: {checkpoint_path}")
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(
        checkpoint_path,
        map_location=resolved_device,
        weights_only=True,
    )
    model_class_name = checkpoint.get("model_class")
    if model_class_name not in MODEL_CLASSES:
        raise ValueError(f"unsupported model class in checkpoint: {model_class_name}")
    model_class = MODEL_CLASSES[model_class_name]
    model = model_class(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(resolved_device)
    model.eval()
    return model


def predict_normalized_batch(
    model: torch.nn.Module,
    inputs: np.ndarray,
    input_mask: np.ndarray,
    *,
    batch_size: int = 1024,
) -> np.ndarray:
    """Predict normalized future coordinates for batches of 10-frame inputs."""
    inputs = np.asarray(inputs, dtype=np.float32)
    input_mask = np.asarray(input_mask, dtype=bool)
    if inputs.ndim != 3 or inputs.shape[1:] != (10, 2):
        raise ValueError("inputs must have shape (batch, 10, 2)")
    if input_mask.shape != inputs.shape[:2]:
        raise ValueError("input_mask must match the batch and time dimensions")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if not np.isfinite(inputs[input_mask]).all():
        raise ValueError("visible input coordinates must be finite")
    if len(inputs) == 0:
        prediction_length = int(getattr(model, "prediction_length", 5))
        return np.empty((0, prediction_length, 2), dtype=np.float32)

    safe_inputs = np.where(input_mask[..., None], inputs, 0.0)
    try:
        model_device = next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("model must have parameters") from error

    was_training = model.training
    model.eval()
    predictions: list[np.ndarray] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(inputs), batch_size):
                end = start + batch_size
                coordinates_tensor = torch.from_numpy(safe_inputs[start:end]).to(model_device)
                mask_tensor = torch.from_numpy(input_mask[start:end]).to(model_device)
                batch_predictions = model(coordinates_tensor, mask_tensor)
                expected_shape = (
                    min(end, len(inputs)) - start,
                    int(getattr(model, "prediction_length", 5)),
                    2,
                )
                if tuple(batch_predictions.shape) != expected_shape:
                    raise ValueError(
                        f"model returned {tuple(batch_predictions.shape)}, "
                        f"expected {expected_shape}"
                    )
                predictions.append(batch_predictions.cpu().numpy())
    finally:
        model.train(was_training)
    return np.concatenate(predictions, axis=0)


def predict_trajectory(
    model: torch.nn.Module,
    observed_coordinates: np.ndarray,
    visibility_mask: np.ndarray,
    *,
    width: int,
    height: int,
) -> np.ndarray:
    """Predict five future positions in pixels from ten observations in pixels.

    Missing input coordinates may be NaN or any placeholder; the visibility
    mask excludes them before normalization and inference.
    """
    observed_coordinates = np.asarray(observed_coordinates, dtype=np.float32)
    visibility_mask = np.asarray(visibility_mask, dtype=bool)
    if width < 2 or height < 2:
        raise ValueError("width and height must be at least 2")
    if observed_coordinates.shape != (10, 2):
        raise ValueError("observed_coordinates must have shape (10, 2)")
    if visibility_mask.shape != (10,):
        raise ValueError("visibility_mask must contain 10 values")
    if not np.isfinite(observed_coordinates[visibility_mask]).all():
        raise ValueError("visible input coordinates must be finite")
    if (
        (observed_coordinates[visibility_mask, 0] < 0).any()
        or (observed_coordinates[visibility_mask, 0] >= width).any()
        or (observed_coordinates[visibility_mask, 1] < 0).any()
        or (observed_coordinates[visibility_mask, 1] >= height).any()
    ):
        raise ValueError("visible input coordinates must be within video dimensions")

    normalized = np.zeros((10, 2), dtype=np.float32)
    normalized[visibility_mask] = observed_coordinates[visibility_mask] / np.asarray(
        [width - 1, height - 1],
        dtype=np.float32,
    )
    normalized_predictions = predict_normalized_batch(
        model,
        normalized[None, ...],
        visibility_mask[None, ...],
    )[0]
    return normalized_predictions * np.asarray(
        [width - 1, height - 1],
        dtype=np.float32,
    )
