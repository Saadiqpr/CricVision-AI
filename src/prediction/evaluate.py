"""Evaluation utilities for trajectory-prediction models."""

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
