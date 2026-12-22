"""Evaluation utilities for trajectory-prediction models."""

from pathlib import Path

import numpy as np


def masked_mean_squared_error(
    targets: np.ndarray,
    predictions: np.ndarray,
    target_mask: np.ndarray,
) -> float:
    """Compute MSE over visible target frames only.

    ``target_mask`` has the target tensor's shape without its final coordinate
    axis, for example ``(batch, prediction_frames)`` for ``(batch, frames, 2)``.
    """
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    target_mask = np.asarray(target_mask, dtype=bool)

    if targets.shape != predictions.shape or targets.ndim < 2:
        raise ValueError("targets and predictions must have identical coordinate-array shapes")
    if target_mask.shape != targets.shape[:-1]:
        raise ValueError("target_mask must match the target dimensions before coordinates")
    if not target_mask.any():
        raise ValueError("cannot evaluate a batch with no visible target frames")

    errors = targets[target_mask] - predictions[target_mask]
    if not np.isfinite(errors).all():
        raise ValueError("visible targets and predictions must be finite")
    return float(np.mean(np.square(errors)))


def compute_trajectory_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    target_mask: np.ndarray,
    *,
    width: int,
    height: int,
) -> dict[str, float]:
    """Compute masked MAE, RMSE, ADE, and FDE in original video pixels.

    Target and prediction coordinates are normalized using ``width - 1`` and
    ``height - 1``, matching the dataset pipeline.
    """
    targets = np.asarray(targets, dtype=np.float64)
    predictions = np.asarray(predictions, dtype=np.float64)
    target_mask = np.asarray(target_mask, dtype=bool)
    if width < 2 or height < 2:
        raise ValueError("width and height must be at least 2")
    if targets.ndim != 3 or targets.shape[-1] != 2:
        raise ValueError("targets must have shape (batch, time, 2)")
    if predictions.shape != targets.shape:
        raise ValueError("predictions must have the same shape as targets")
    if target_mask.shape != targets.shape[:2]:
        raise ValueError("target_mask must match the batch and time dimensions")
    if not target_mask.any():
        raise ValueError("cannot evaluate a batch with no visible target frames")
    if not np.isfinite(targets[target_mask]).all():
        raise ValueError("visible targets must be finite")
    if not np.isfinite(predictions[target_mask]).all():
        raise ValueError("predictions for visible targets must be finite")

    pixel_scale = np.asarray([width - 1, height - 1], dtype=np.float64)
    errors = (predictions - targets) * pixel_scale
    visible_errors = errors[target_mask]
    distances = np.linalg.norm(errors, axis=-1)
    ade = float(distances[target_mask].mean())

    final_distances = []
    for row_index, row_mask in enumerate(target_mask):
        visible_indices = np.flatnonzero(row_mask)
        if visible_indices.size:
            final_distances.append(distances[row_index, visible_indices[-1]])

    return {
        "mae": float(np.abs(visible_errors).mean()),
        "rmse": float(np.sqrt(np.square(visible_errors).mean())),
        "ade": ade,
        "fde": float(np.mean(final_distances)),
    }


def constant_velocity_baseline(
    inputs: np.ndarray,
    input_mask: np.ndarray,
    *,
    prediction_length: int = 5,
) -> np.ndarray:
    """Extrapolate the last two visible normalized points at constant velocity."""
    inputs = np.asarray(inputs, dtype=np.float64)
    input_mask = np.asarray(input_mask, dtype=bool)
    if inputs.ndim != 3 or inputs.shape[-1] != 2:
        raise ValueError("inputs must have shape (batch, time, 2)")
    if input_mask.shape != inputs.shape[:2]:
        raise ValueError("input_mask must match the batch and time dimensions")
    if prediction_length < 1:
        raise ValueError("prediction_length must be positive")
    if not input_mask.any(axis=1).all():
        raise ValueError("each trajectory needs at least one visible input position")
    if not np.isfinite(inputs[input_mask]).all():
        raise ValueError("visible input coordinates must be finite")

    predictions = np.empty(
        (inputs.shape[0], prediction_length, 2),
        dtype=np.float32,
    )
    for row_index, row_mask in enumerate(input_mask):
        visible_indices = np.flatnonzero(row_mask)
        last_index = visible_indices[-1]
        last_position = inputs[row_index, last_index]
        velocity = np.zeros(2, dtype=np.float64)
        if visible_indices.size > 1:
            previous_index = visible_indices[-2]
            frame_delta = last_index - previous_index
            velocity = (
                last_position - inputs[row_index, previous_index]
            ) / frame_delta
        input_end = inputs.shape[1] - 1
        first_future_offset = input_end - last_index + 1
        future_steps = first_future_offset + np.arange(
            prediction_length,
            dtype=np.float64,
        )
        predictions[row_index] = last_position + future_steps[:, None] * velocity
    return predictions


def plot_prediction_comparison(
    inputs: np.ndarray,
    input_mask: np.ndarray,
    targets: np.ndarray,
    target_mask: np.ndarray,
    predictions: np.ndarray,
    output_path: str | Path,
    *,
    width: int,
    height: int,
    sample_index: int = 0,
) -> Path:
    """Plot observed, visible target, and predicted positions for one window."""
    import matplotlib.pyplot as plt

    inputs = np.asarray(inputs, dtype=np.float64)
    input_mask = np.asarray(input_mask, dtype=bool)
    targets = np.asarray(targets, dtype=np.float64)
    target_mask = np.asarray(target_mask, dtype=bool)
    predictions = np.asarray(predictions, dtype=np.float64)
    if inputs.ndim != 3 or inputs.shape[-1] != 2:
        raise ValueError("inputs must have shape (batch, time, 2)")
    if input_mask.shape != inputs.shape[:2]:
        raise ValueError("input_mask must match the batch and time dimensions")
    if targets.ndim != 3 or targets.shape[-1] != 2:
        raise ValueError("targets must have shape (batch, time, 2)")
    if target_mask.shape != targets.shape[:2]:
        raise ValueError("target_mask must match the batch and time dimensions")
    if predictions.shape != targets.shape:
        raise ValueError("predictions must have the same shape as targets")
    if not 0 <= sample_index < len(inputs):
        raise IndexError("sample_index is outside the input batch")
    if width < 2 or height < 2:
        raise ValueError("width and height must be at least 2")

    scale = np.asarray([width - 1, height - 1], dtype=np.float64)
    observed = inputs[sample_index, input_mask[sample_index]] * scale
    visible_targets = targets[sample_index, target_mask[sample_index]] * scale
    visible_predictions = predictions[sample_index, target_mask[sample_index]] * scale
    predicted_path = predictions[sample_index] * scale

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 6))
    if len(observed):
        axis.scatter(observed[:, 0], observed[:, 1], marker="o", label="Observed")
    if len(visible_targets):
        axis.scatter(
            visible_targets[:, 0],
            visible_targets[:, 1],
            marker="o",
            label="Visible targets",
        )
        axis.scatter(
            visible_predictions[:, 0],
            visible_predictions[:, 1],
            marker="x",
            label="Predicted at visible targets",
        )
    axis.plot(
        predicted_path[:, 0],
        predicted_path[:, 1],
        ":",
        alpha=0.65,
        label="Predicted horizon",
    )
    axis.set(
        title="Trajectory Prediction Comparison",
        xlabel="X (pixels)",
        ylabel="Y (pixels)",
        xlim=(0, width - 1),
        ylim=(height - 1, 0),
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def plot_attention_heatmap(
    attention_weights: np.ndarray,
    output_path: str | Path,
    *,
    sample_index: int = 0,
    layer: int = 0,
    head: int = 0,
) -> Path:
    """Save an attention heatmap from Attention-LSTM or Transformer weights.

    Attention-LSTM weights use shape ``(batch, time)``. Transformer weights
    use shape ``(layers, batch, heads, query, key)``.
    """
    import matplotlib.pyplot as plt

    if hasattr(attention_weights, "detach"):
        attention_weights = attention_weights.detach().cpu().numpy()
    weights = np.asarray(attention_weights, dtype=np.float64)
    if weights.ndim == 2:
        if not 0 <= sample_index < weights.shape[0]:
            raise IndexError("sample_index is outside the attention batch")
        heatmap = weights[sample_index][None, :]
        query_label = "Context"
    elif weights.ndim == 5:
        if not 0 <= layer < weights.shape[0]:
            raise IndexError("layer is outside the attention weights")
        if not 0 <= sample_index < weights.shape[1]:
            raise IndexError("sample_index is outside the attention batch")
        if not 0 <= head < weights.shape[2]:
            raise IndexError("head is outside the attention weights")
        heatmap = weights[layer, sample_index, head]
        query_label = "Query frame"
    else:
        raise ValueError(
            "attention_weights must have shape (batch, time) or "
            "(layers, batch, heads, query, key)"
        )
    if heatmap.ndim != 2 or not np.isfinite(heatmap).all():
        raise ValueError("attention weights must be a finite two-dimensional map")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    image = axis.imshow(heatmap, aspect="auto", interpolation="nearest", cmap="viridis")
    axis.set(
        title="Temporal Attention Weights",
        xlabel="Input key frame",
        ylabel=query_label,
    )
    figure.colorbar(image, ax=axis, label="Attention weight")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path
