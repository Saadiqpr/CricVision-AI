"""Synthetic cricket-ball trajectory generation and sequence preparation.

The generated CSV follows ``DATA_FORMAT.md``. Windowing splits deliveries
before extracting 10-frame inputs and 5-frame prediction targets, so frames
from one delivery cannot leak across dataset partitions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CSV_COLUMNS = [
    "delivery_id",
    "frame",
    "time_sec",
    "x",
    "y",
    "visible",
    "bounce",
    "confidence",
]

DEFAULT_SEED = 42
DEFAULT_DELIVERIES = 2_000
DEFAULT_WIDTH = 1_280
DEFAULT_HEIGHT = 720
DEFAULT_FPS = 60
DEFAULT_MIN_FRAMES = 18
DEFAULT_MAX_FRAMES = 60
MIN_VALID_FRAMES = 1
INPUT_LENGTH = 10
PREDICTION_LENGTH = 5

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV_PATH = PROJECT_ROOT / "data" / "synthetic" / "generated_trajectories.csv"
DEFAULT_NUMPY_PATH = PROJECT_ROOT / "data" / "trajectories" / "trajectory_sequences.npz"
DEFAULT_GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"


def _validate_video_parameters(width: int, height: int, fps: int) -> None:
    if width < 2 or height < 2 or fps < 1:
        raise ValueError("width and height must be at least 2 and fps must be positive")


def _validate_frame_range(min_frames: int, max_frames: int) -> None:
    if min_frames < 1:
        raise ValueError("min_frames must be positive")
    if max_frames < min_frames:
        raise ValueError("max_frames must be greater than or equal to min_frames")


def generate_trajectory(
    delivery_id: int,
    rng: np.random.Generator | None = None,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
    min_frames: int = DEFAULT_MIN_FRAMES,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> pd.DataFrame:
    """Generate one variable-length, pixel-coordinate delivery.

    The ball follows discrete projectile motion with downward gravity. A
    randomized pitch height determines the bounce position; each impact loses
    a randomized fraction of kinetic energy. A small sinusoidal displacement
    models lateral swing.
    """
    _validate_video_parameters(width, height, fps)
    _validate_frame_range(min_frames, max_frames)
    if delivery_id < 1:
        raise ValueError("delivery_id must be a positive integer")
    if rng is None:
        rng = np.random.default_rng(DEFAULT_SEED)

    release_x = rng.uniform(width * 0.08, width * 0.30)
    release_y = rng.uniform(height * 0.11, height * 0.34)
    horizontal_velocity = rng.uniform(width * 0.20, width * 0.47)
    vertical_velocity = rng.uniform(height * 0.39, height * 0.64)
    gravity = rng.uniform(height * 1.12, height * 1.68)
    ground_y = rng.uniform(height * 0.76, height * 0.92)
    swing_amplitude = rng.uniform(-width * 0.012, width * 0.012)
    swing_frequency = rng.uniform(0.7, 1.7)
    swing_phase = rng.uniform(0, 2 * np.pi)

    x = float(release_x)
    y = float(release_y)
    vx = float(horizontal_velocity)
    vy = float(vertical_velocity)
    rows: list[dict[str, Any]] = []

    for frame in range(max_frames):
        if frame > 0:
            time_sec = frame / fps
            previous_time = (frame - 1) / fps
            previous_swing = swing_amplitude * np.sin(
                2 * np.pi * swing_frequency * previous_time + swing_phase
            )
            current_swing = swing_amplitude * np.sin(
                2 * np.pi * swing_frequency * time_sec + swing_phase
            )
            x += vx / fps + current_swing - previous_swing
            previous_y = y
            vy += gravity / fps
            y += vy / fps
            bounce = 0

            if y >= ground_y and vy > 0 and previous_y < ground_y:
                y = ground_y
                bounce = 1
                energy_retention = np.sqrt(rng.uniform(0.35, 0.65))
                vx *= energy_retention
                vy = -vy * energy_retention
        else:
            bounce = 0

        rows.append(
            {
                "delivery_id": delivery_id,
                "frame": frame,
                "time_sec": frame / fps,
                "x": float(np.clip(x, 0, width - 1)),
                "y": float(np.clip(y, 0, height - 1)),
                "visible": 1,
                "bounce": bounce,
                "confidence": float(rng.uniform(0.82, 0.99)),
            }
        )

    sampled_frames = int(rng.integers(min_frames, max_frames + 1))
    return pd.DataFrame(rows[:sampled_frames], columns=CSV_COLUMNS)


def generate_dataset(
    num_deliveries: int = DEFAULT_DELIVERIES,
    seed: int = DEFAULT_SEED,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
    min_frames: int = DEFAULT_MIN_FRAMES,
    max_frames: int = DEFAULT_MAX_FRAMES,
) -> pd.DataFrame:
    """Generate a reproducible trajectory table for ``num_deliveries``."""
    if num_deliveries < 1:
        raise ValueError("num_deliveries must be positive")

    rng = np.random.default_rng(seed)
    trajectories = [
        generate_trajectory(
            delivery_id,
            rng,
            width=width,
            height=height,
            fps=fps,
            min_frames=min_frames,
            max_frames=max_frames,
        )
        for delivery_id in range(1, num_deliveries + 1)
    ]
    dataset = pd.concat(trajectories, ignore_index=True)
    validate_dataset(
        dataset,
        width=width,
        height=height,
        fps=fps,
        min_frames=min_frames,
        max_frames=max_frames,
        expected_deliveries=num_deliveries,
    )
    return dataset


def validate_dataset(
    data: pd.DataFrame,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
    min_frames: int = MIN_VALID_FRAMES,
    max_frames: int = DEFAULT_MAX_FRAMES,
    expected_deliveries: int | None = None,
) -> None:
    """Validate schema, frame timing, visibility, coordinates, and bounce flags.

    Raises:
        ValueError: If any row or delivery violates the trajectory data contract.
    """
    _validate_video_parameters(width, height, fps)
    _validate_frame_range(min_frames, max_frames)
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError("dataset must be a non-empty pandas DataFrame")
    if list(data.columns) != CSV_COLUMNS:
        raise ValueError(f"columns must match the CSV contract exactly: {CSV_COLUMNS}")

    numeric: dict[str, pd.Series] = {}
    for column in ("delivery_id", "frame", "time_sec", "x", "y", "visible", "bounce", "confidence"):
        converted = pd.to_numeric(data[column], errors="coerce")
        blank = data[column].isna() | data[column].astype(str).str.strip().eq("")
        if ((~blank) & converted.isna()).any():
            raise ValueError(f"{column} values must be numeric or blank")
        numeric[column] = converted

    if numeric["delivery_id"].isna().any() or not np.isfinite(numeric["delivery_id"]).all():
        raise ValueError("delivery_id values must be finite positive integers")
    if (numeric["delivery_id"] < 1).any():
        raise ValueError("delivery_id values must be positive integers")
    if not np.equal(numeric["delivery_id"], np.floor(numeric["delivery_id"])).all():
        raise ValueError("delivery_id values must be integers")
    if numeric["frame"].isna().any() or not np.isfinite(numeric["frame"]).all():
        raise ValueError("frame values must be finite non-negative integers")
    if (numeric["frame"] < 0).any():
        raise ValueError("frame values must be non-negative integers")
    if not np.equal(numeric["frame"], np.floor(numeric["frame"])).all():
        raise ValueError("frame values must be integers")
    if numeric["time_sec"].isna().any() or not np.isfinite(numeric["time_sec"]).all():
        raise ValueError("time_sec values must be finite numeric values")

    visible = numeric["visible"]
    bounce = numeric["bounce"]
    if visible.isna().any() or not visible.isin((0, 1)).all():
        raise ValueError("visible values must be binary")
    if bounce.isna().any() or not bounce.isin((0, 1)).all():
        raise ValueError("bounce values must be binary")

    visible_rows = visible == 1
    invisible_rows = ~visible_rows
    x_values = numeric["x"].to_numpy(dtype=float)
    y_values = numeric["y"].to_numpy(dtype=float)
    if not np.isfinite(x_values[visible_rows]).all() or not np.isfinite(y_values[visible_rows]).all():
        raise ValueError("visible detections must have finite x and y coordinates")
    if (
        (x_values[visible_rows] < 0).any()
        or (x_values[visible_rows] >= width).any()
        or (y_values[visible_rows] < 0).any()
        or (y_values[visible_rows] >= height).any()
    ):
        raise ValueError("visible coordinates must be within the original video dimensions")
    if not np.isnan(x_values[invisible_rows]).all() or not np.isnan(y_values[invisible_rows]).all():
        raise ValueError("missing detections must have blank x and y coordinates")
    if ((bounce == 1) & ~visible_rows).any():
        raise ValueError("bounce events must be visible")

    confidence = numeric["confidence"]
    confidence_present = confidence.notna()
    if not confidence[confidence_present].between(0, 1).all():
        raise ValueError("confidence values must be between 0 and 1 or blank")

    ids = numeric["delivery_id"].astype(np.int64)
    frames = numeric["frame"].astype(np.int64)
    times = numeric["time_sec"].to_numpy(dtype=float)
    for delivery_id in ids.unique():
        indexes = np.flatnonzero(ids.to_numpy() == delivery_id)
        delivery_frames = frames.iloc[indexes].to_numpy()
        order = np.argsort(delivery_frames)
        delivery_frames = delivery_frames[order]
        if len(delivery_frames) < min_frames or len(delivery_frames) > max_frames:
            raise ValueError(
                f"delivery {delivery_id} must have between {min_frames} and {max_frames} frames"
            )
        if not np.array_equal(delivery_frames, np.arange(len(delivery_frames))):
            raise ValueError(f"delivery {delivery_id} frames must start at zero and be consecutive")
        delivery_times = times[indexes][order]
        if not np.allclose(delivery_times, delivery_frames / fps, rtol=0, atol=1e-6):
            raise ValueError(f"delivery {delivery_id} time_sec must equal frame / fps")

    delivery_count = ids.nunique()
    if expected_deliveries is not None and delivery_count != expected_deliveries:
        raise ValueError(f"expected {expected_deliveries} deliveries, found {delivery_count}")


def split_delivery_ids(
    delivery_ids: np.ndarray | list[int],
    seed: int = DEFAULT_SEED,
    *,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, np.ndarray]:
    """Split unique delivery IDs before any sliding windows are generated."""
    ratios = np.asarray([train_ratio, validation_ratio, test_ratio], dtype=float)
    if (ratios <= 0).any() or not np.isclose(ratios.sum(), 1.0):
        raise ValueError("train, validation, and test ratios must be positive and sum to 1")
    unique_ids = np.unique(np.asarray(delivery_ids))
    if len(unique_ids) < 3:
        raise ValueError("at least three unique deliveries are required for split datasets")

    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_ids)
    train_end = max(1, int(np.floor(len(shuffled) * train_ratio)))
    validation_count = max(1, int(np.floor(len(shuffled) * validation_ratio)))
    if train_end + validation_count >= len(shuffled):
        train_end = len(shuffled) - 2
        validation_count = 1
    validation_end = train_end + validation_count
    return {
        "train": shuffled[:train_end],
        "validation": shuffled[train_end:validation_end],
        "test": shuffled[validation_end:],
    }


def create_sliding_windows(
    data: pd.DataFrame,
    input_length: int = INPUT_LENGTH,
    prediction_length: int = PREDICTION_LENGTH,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> dict[str, np.ndarray]:
    """Create normalized windows with visibility masks and right-padding.

    Deliveries shorter than one input/target window produce one padded sample.
    Missing detections and padded frames are represented by zero coordinates
    with a false mask; they are never mistaken for observed points.
    """
    if input_length < 1 or prediction_length < 1:
        raise ValueError("input_length and prediction_length must be positive")
    _validate_video_parameters(width, height, DEFAULT_FPS)
    sequence_length = input_length + prediction_length
    inputs: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    input_masks: list[np.ndarray] = []
    target_masks: list[np.ndarray] = []
    sequence_delivery_ids: list[int] = []
    window_start_frames: list[int] = []

    for delivery_id, delivery in data.groupby("delivery_id", sort=True):
        delivery = delivery.sort_values("frame")
        frames = pd.to_numeric(delivery["frame"], errors="coerce").to_numpy(dtype=np.int64)
        visible = pd.to_numeric(delivery["visible"], errors="coerce").to_numpy(dtype=int) == 1
        coordinates = np.column_stack(
            (
                pd.to_numeric(delivery["x"], errors="coerce").to_numpy(dtype=float),
                pd.to_numeric(delivery["y"], errors="coerce").to_numpy(dtype=float),
            )
        )
        valid = visible & np.isfinite(coordinates).all(axis=1)
        normalized = np.zeros_like(coordinates, dtype=np.float64)
        normalized[valid] = coordinates[valid] / np.asarray(
            [width - 1, height - 1], dtype=np.float64
        )

        starts = range(len(delivery) - sequence_length + 1) if len(delivery) >= sequence_length else (0,)
        for start in starts:
            real_frames = min(sequence_length, len(delivery) - start)
            end = start + real_frames
            if not np.all(np.diff(frames[start:end]) == 1):
                continue
            padded_coordinates = np.zeros((sequence_length, 2), dtype=np.float64)
            padded_mask = np.zeros(sequence_length, dtype=bool)
            padded_coordinates[:real_frames] = normalized[start:end]
            padded_mask[:real_frames] = valid[start:end]

            inputs.append(padded_coordinates[:input_length])
            targets.append(padded_coordinates[input_length:])
            input_masks.append(padded_mask[:input_length])
            target_masks.append(padded_mask[input_length:])
            sequence_delivery_ids.append(int(delivery_id))
            window_start_frames.append(int(frames[start]))

    return {
        "X": np.asarray(inputs, dtype=np.float32).reshape(-1, input_length, 2),
        "y": np.asarray(targets, dtype=np.float32).reshape(-1, prediction_length, 2),
        "X_mask": np.asarray(input_masks, dtype=bool).reshape(-1, input_length),
        "y_mask": np.asarray(target_masks, dtype=bool).reshape(-1, prediction_length),
        "delivery_ids": np.asarray(sequence_delivery_ids, dtype=np.int64),
        "start_frames": np.asarray(window_start_frames, dtype=np.int64),
    }


def pad_delivery_sequences(
    data: pd.DataFrame,
    max_length: int = DEFAULT_MAX_FRAMES,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
) -> dict[str, np.ndarray]:
    """Pad full delivery tracks and return frame/visibility masks.

    ``frame_mask`` distinguishes real frames from right-padding.
    ``visibility_mask`` is true only when the frame has detected coordinates.
    Call this after splitting by delivery ID when preparing model partitions.
    """
    if max_length < 1:
        raise ValueError("max_length must be positive")
    validate_dataset(
        data,
        width=width,
        height=height,
        fps=fps,
        min_frames=1,
        max_frames=max_length,
    )

    delivery_ids = np.sort(data["delivery_id"].unique()).astype(np.int64)
    coordinates = np.zeros((len(delivery_ids), max_length, 2), dtype=np.float32)
    frame_mask = np.zeros((len(delivery_ids), max_length), dtype=bool)
    visibility_mask = np.zeros((len(delivery_ids), max_length), dtype=bool)
    scale = np.asarray([width - 1, height - 1], dtype=np.float64)

    for row_index, delivery_id in enumerate(delivery_ids):
        delivery = data[data["delivery_id"] == delivery_id].sort_values("frame")
        frame_count = len(delivery)
        frame_mask[row_index, :frame_count] = True
        x = pd.to_numeric(delivery["x"], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(delivery["y"], errors="coerce").to_numpy(dtype=float)
        visible = pd.to_numeric(delivery["visible"], errors="coerce").to_numpy(dtype=bool)
        valid = visible & np.isfinite(x) & np.isfinite(y)
        visibility_mask[row_index, :frame_count] = valid
        coordinates[row_index, :frame_count][valid] = (
            np.column_stack((x[valid], y[valid])) / scale
        ).astype(np.float32)

    return {
        "delivery_ids": delivery_ids,
        "coordinates": coordinates,
        "frame_mask": frame_mask,
        "visibility_mask": visibility_mask,
    }


def create_dataset_splits(
    data: pd.DataFrame,
    seed: int = DEFAULT_SEED,
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
) -> dict[str, dict[str, np.ndarray]]:
    """Split deliveries first, then prepare normalized sliding windows."""
    validate_dataset(data, width=width, height=height, fps=fps)
    id_splits = split_delivery_ids(data["delivery_id"].unique(), seed)
    splits: dict[str, dict[str, np.ndarray]] = {}
    for split_name, delivery_ids in id_splits.items():
        subset = data[data["delivery_id"].isin(delivery_ids)]
        sequences = create_sliding_windows(subset, width=width, height=height)
        sequences["split_delivery_ids"] = np.asarray(delivery_ids, dtype=np.int64)
        padded = pad_delivery_sequences(
            subset,
            width=width,
            height=height,
            fps=fps,
        )
        sequences["padded_delivery_ids"] = padded["delivery_ids"]
        sequences["padded_coordinates"] = padded["coordinates"]
        sequences["padded_frame_mask"] = padded["frame_mask"]
        sequences["padded_visibility_mask"] = padded["visibility_mask"]
        splits[split_name] = sequences
    return splits


def export_dataset(
    data: pd.DataFrame,
    csv_path: str | Path = DEFAULT_CSV_PATH,
    numpy_path: str | Path = DEFAULT_NUMPY_PATH,
    *,
    seed: int = DEFAULT_SEED,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
) -> dict[str, Path]:
    """Export contract CSV and compressed NumPy sliding-window partitions."""
    validate_dataset(data, width=width, height=height, fps=fps)
    csv_path = Path(csv_path)
    numpy_path = Path(numpy_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    numpy_path.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(csv_path, index=False, columns=CSV_COLUMNS)

    splits = create_dataset_splits(data, seed, width=width, height=height, fps=fps)
    arrays: dict[str, np.ndarray] = {}
    for split_name, sequences in splits.items():
        arrays[f"X_{split_name}"] = sequences["X"]
        arrays[f"X_mask_{split_name}"] = sequences["X_mask"]
        arrays[f"y_{split_name}"] = sequences["y"]
        arrays[f"y_mask_{split_name}"] = sequences["y_mask"]
        arrays[f"delivery_ids_{split_name}"] = sequences["delivery_ids"]
        arrays[f"start_frames_{split_name}"] = sequences["start_frames"]
        arrays[f"split_delivery_ids_{split_name}"] = sequences["split_delivery_ids"]
        arrays[f"padded_delivery_ids_{split_name}"] = sequences["padded_delivery_ids"]
        arrays[f"padded_coordinates_{split_name}"] = sequences["padded_coordinates"]
        arrays[f"padded_frame_mask_{split_name}"] = sequences["padded_frame_mask"]
        arrays[f"padded_visibility_mask_{split_name}"] = sequences[
            "padded_visibility_mask"
        ]
    np.savez_compressed(numpy_path, **arrays)
    return {"csv": csv_path, "numpy": numpy_path}


def plot_trajectories(
    data: pd.DataFrame,
    output_path: str | Path = DEFAULT_GRAPHS_DIR / "trajectory_samples.png",
    *,
    sample_size: int = 10,
    seed: int = DEFAULT_SEED,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> Path:
    """Plot up to 10 randomly selected trajectories and their bounce points."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive")
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ids = data["delivery_id"].unique()
    rng = np.random.default_rng(seed)
    chosen_ids = rng.choice(ids, size=min(sample_size, len(ids)), replace=False)

    figure, axis = plt.subplots(figsize=(12, 7))
    for delivery_id in chosen_ids:
        delivery = data[data["delivery_id"] == delivery_id].sort_values("frame")
        axis.plot(delivery["x"], delivery["y"], linewidth=1.5, label=f"Delivery {delivery_id}")
        bounce_points = delivery[delivery["bounce"] == 1]
        if not bounce_points.empty:
            axis.scatter(bounce_points["x"], bounce_points["y"], marker="x", s=55, color="black")
    axis.set(title=f"{len(chosen_ids)} Synthetic Cricket-Ball Trajectories", xlabel="X (pixels)", ylabel="Y (pixels)")
    axis.set_xlim(0, width - 1)
    axis.set_ylim(height - 1, 0)
    axis.grid(alpha=0.25)
    axis.legend(fontsize="small", ncol=2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def plot_bounce_points(
    data: pd.DataFrame,
    output_path: str | Path = DEFAULT_GRAPHS_DIR / "bounce_points.png",
    *,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> Path:
    """Plot bounce locations for all deliveries that contain a bounce."""
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bounce_points = data[data["bounce"] == 1]

    figure, axis = plt.subplots(figsize=(12, 7))
    if bounce_points.empty:
        axis.text(0.5, 0.5, "No bounce points in dataset", ha="center", va="center")
    else:
        axis.scatter(
            bounce_points["x"],
            bounce_points["y"],
            c=bounce_points["delivery_id"],
            cmap="viridis",
            alpha=0.75,
            s=20,
        )
    axis.set(title="Synthetic Bounce Locations", xlabel="X (pixels)", ylabel="Y (pixels)")
    axis.set_xlim(0, width - 1)
    axis.set_ylim(height - 1, 0)
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def generate_and_export_dataset(
    num_deliveries: int = DEFAULT_DELIVERIES,
    seed: int = DEFAULT_SEED,
    *,
    csv_path: str | Path = DEFAULT_CSV_PATH,
    numpy_path: str | Path = DEFAULT_NUMPY_PATH,
    graphs_dir: str | Path = DEFAULT_GRAPHS_DIR,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    fps: int = DEFAULT_FPS,
) -> dict[str, Path]:
    """Generate, validate, export, and visualize a complete synthetic dataset."""
    data = generate_dataset(
        num_deliveries,
        seed,
        width=width,
        height=height,
        fps=fps,
    )
    outputs = export_dataset(
        data,
        csv_path,
        numpy_path,
        seed=seed,
        width=width,
        height=height,
        fps=fps,
    )
    graphs_dir = Path(graphs_dir)
    outputs["trajectory_plot"] = plot_trajectories(
        data,
        graphs_dir / "trajectory_samples.png",
        seed=seed,
        width=width,
        height=height,
    )
    outputs["bounce_plot"] = plot_bounce_points(
        data,
        graphs_dir / "bounce_points.png",
        width=width,
        height=height,
    )
    return outputs
