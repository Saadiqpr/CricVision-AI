"""Reproducible PyTorch training utilities for trajectory-prediction models."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 128
DEFAULT_MAX_EPOCHS = 30
DEFAULT_EARLY_STOPPING_PATIENCE = 5
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_MAX_GRAD_NORM = 1.0


def set_random_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and PyTorch for repeatable experiments."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_npz_splits(path: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Load the existing compressed train/validation/test dataset contract."""
    path = Path(path)
    required_keys = {
        split: (
            f"X_{split}",
            f"y_{split}",
            f"X_mask_{split}",
            f"y_mask_{split}",
        )
        for split in ("train", "validation", "test")
    }
    with np.load(path, allow_pickle=False) as archive:
        missing = sorted(
            key
            for keys in required_keys.values()
            for key in keys
            if key not in archive
        )
        if missing:
            raise ValueError(f"dataset archive is missing required arrays: {missing}")
        return {
            split: {
                "X": archive[keys[0]].copy(),
                "y": archive[keys[1]].copy(),
                "X_mask": archive[keys[2]].copy(),
                "y_mask": archive[keys[3]].copy(),
            }
            for split, keys in required_keys.items()
        }


def _validated_tensors(
    split: Mapping[str, Any],
    *,
    name: str,
    prediction_length: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    required = ("X", "y", "X_mask", "y_mask")
    missing = [key for key in required if key not in split]
    if missing:
        raise ValueError(f"{name} split is missing arrays: {missing}")

    coordinates = np.asarray(split["X"], dtype=np.float32)
    targets = np.asarray(split["y"], dtype=np.float32)
    input_mask = np.asarray(split["X_mask"], dtype=bool)
    target_mask = np.asarray(split["y_mask"], dtype=bool)
    if coordinates.ndim != 3 or coordinates.shape[-1] != 2:
        raise ValueError(f"{name} X must have shape (samples, input_frames, 2)")
    if coordinates.shape[1] != 10:
        raise ValueError(f"{name} X must contain 10 input frames")
    if targets.ndim != 3 or targets.shape[-1] != 2:
        raise ValueError(f"{name} y must have shape (samples, target_frames, 2)")
    if len(coordinates) == 0 or len(targets) != len(coordinates):
        raise ValueError(f"{name} split must contain matching non-empty X and y arrays")
    if targets.shape[1] != prediction_length:
        raise ValueError(
            f"{name} y must contain {prediction_length} prediction frames"
        )
    if input_mask.shape != coordinates.shape[:2]:
        raise ValueError(f"{name} X_mask must match X's sample and time dimensions")
    if target_mask.shape != targets.shape[:2]:
        raise ValueError(f"{name} y_mask must match y's sample and time dimensions")
    if not np.isfinite(coordinates[input_mask]).all():
        raise ValueError(f"{name} visible input coordinates must be finite")
    if not np.isfinite(targets[target_mask]).all():
        raise ValueError(f"{name} visible target coordinates must be finite")
    if not target_mask.any():
        raise ValueError(f"{name} split has no visible target frames")

    coordinates = np.where(input_mask[..., None], coordinates, 0.0)
    targets = np.where(target_mask[..., None], targets, 0.0)
    return (
        torch.from_numpy(np.ascontiguousarray(coordinates)),
        torch.from_numpy(np.ascontiguousarray(targets)),
        torch.from_numpy(np.ascontiguousarray(input_mask)),
        torch.from_numpy(np.ascontiguousarray(target_mask)),
    )


def _masked_mse(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    target_mask: torch.Tensor,
) -> torch.Tensor:
    valid_values = target_mask.sum() * predictions.shape[-1]
    if valid_values.item() == 0:
        raise ValueError("cannot calculate masked loss without visible targets")
    mask = target_mask.unsqueeze(-1).to(dtype=predictions.dtype)
    return ((predictions - targets).square() * mask).sum() / valid_values


def _run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_visible_frames = 0

    for coordinates, targets, input_mask, target_mask in loader:
        if not target_mask.any():
            continue
        coordinates = coordinates.to(device)
        targets = targets.to(device)
        input_mask = input_mask.to(device)
        target_mask = target_mask.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(coordinates, input_mask)
            loss = _masked_mse(predictions, targets, target_mask)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        visible_frames = int(target_mask.sum().item())
        total_loss += float(loss.detach().item()) * visible_frames
        total_visible_frames += visible_frames

    if total_visible_frames == 0:
        raise ValueError("split contains no batches with visible target frames")
    return total_loss / total_visible_frames


def plot_loss_history(
    history: Mapping[str, Any],
    output_path: str | Path,
) -> Path:
    """Save training and validation masked-MSE curves."""
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(history["train_loss"]) + 1)
    axis.plot(epochs, history["train_loss"], label="Training")
    axis.plot(epochs, history["validation_loss"], label="Validation")
    axis.set(
        title="Trajectory Model Loss",
        xlabel="Epoch",
        ylabel="Masked MSE (normalized coordinates)",
    )
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def train_model(
    model: torch.nn.Module,
    train_split: Mapping[str, Any],
    validation_split: Mapping[str, Any],
    checkpoint_path: str | Path,
    *,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_epochs: int = DEFAULT_MAX_EPOCHS,
    patience: int = DEFAULT_EARLY_STOPPING_PATIENCE,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
    seed: int = DEFAULT_SEED,
    device: str | torch.device | None = None,
    history_path: str | Path | None = None,
    loss_plot_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a sequence model and save its best validation checkpoint.

    Create the model after calling ``set_random_seed`` when repeatable weight
    initialization is required; this function seeds data ordering and dropout.
    """
    if learning_rate <= 0 or batch_size < 1 or max_epochs < 1 or patience < 1:
        raise ValueError("learning_rate, batch_size, max_epochs, and patience must be positive")
    if max_grad_norm <= 0:
        raise ValueError("max_grad_norm must be positive")
    if not hasattr(model, "get_config"):
        raise TypeError("model must provide get_config() for checkpoint reconstruction")

    set_random_seed(seed)
    model_config = model.get_config()
    prediction_length = int(model_config["prediction_length"])
    train_tensors = _validated_tensors(
        train_split,
        name="training",
        prediction_length=prediction_length,
    )
    validation_tensors = _validated_tensors(
        validation_split,
        name="validation",
        prediction_length=prediction_length,
    )
    resolved_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model.to(resolved_device)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(*train_tensors),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_loader = DataLoader(
        TensorDataset(*validation_tensors),
        batch_size=batch_size,
        shuffle=False,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = (
        Path(history_path)
        if history_path is not None
        else checkpoint_path.with_suffix(".history.json")
    )
    loss_plot_path = (
        Path(loss_plot_path)
        if loss_plot_path is not None
        else checkpoint_path.with_name(f"{checkpoint_path.stem}_loss.png")
    )
    history: dict[str, Any] = {"train_loss": [], "validation_loss": []}
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in range(1, max_epochs + 1):
        train_loss = _run_epoch(
            model,
            train_loader,
            resolved_device,
            optimizer=optimizer,
            max_grad_norm=max_grad_norm,
        )
        validation_loss = _run_epoch(model, validation_loader, resolved_device)
        history["train_loss"].append(train_loss)
        history["validation_loss"].append(validation_loss)

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            torch.save(
                {
                    "model_class": model.__class__.__name__,
                    "model_config": model_config,
                    "model_state_dict": best_state,
                    "epoch": best_epoch,
                    "validation_loss": best_loss,
                    "seed": seed,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    if best_state is None:
        raise RuntimeError("training ended without producing a model checkpoint")
    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    history["best_validation_loss"] = best_loss

    history_path.parent.mkdir(parents=True, exist_ok=True)
    with history_path.open("w", encoding="utf-8") as history_file:
        json.dump(history, history_file, indent=2)
    plot_loss_history(history, loss_plot_path)
    return {
        "history": history,
        "checkpoint_path": checkpoint_path,
        "history_path": history_path,
        "loss_plot_path": loss_plot_path,
        "device": str(resolved_device),
    }
