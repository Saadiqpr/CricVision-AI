"""Reusable video, trajectory, and model-comparison visualizations."""

from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd

from src.prediction.evaluate import (
    compute_trajectory_metrics,
    constant_velocity_baseline,
)
from src.prediction.predict import predict_normalized_batch

INPUT_LENGTH = 10
PREDICTION_LENGTH = 5

OBSERVED_COLOR = (0, 255, 0)
PREDICTED_COLOR = (0, 0, 255)
ACTUAL_COLOR = (255, 0, 0)
BOUNCE_COLOR = (0, 255, 255)

TrajectorySource = pd.DataFrame | str | Path
Predictor = Any
ForecastRecord = dict[str, Any]
Forecasts = dict[int, dict[str, ForecastRecord]]


def _select_delivery(
    trajectory: TrajectorySource,
    delivery_id: int | None,
) -> tuple[pd.DataFrame, int]:
    if isinstance(trajectory, pd.DataFrame):
        data = trajectory.copy()
    else:
        trajectory_path = Path(trajectory)
        if not trajectory_path.is_file():
            raise FileNotFoundError(f"trajectory CSV does not exist: {trajectory_path}")
        data = pd.read_csv(trajectory_path)

    required = {"delivery_id", "frame", "x", "y", "visible"}
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"trajectory data is missing columns: {sorted(missing_columns)}")
    if data.empty:
        raise ValueError("trajectory data must not be empty")

    numeric_ids = pd.to_numeric(data["delivery_id"], errors="coerce")
    if numeric_ids.isna().any() or not np.isfinite(numeric_ids).all():
        raise ValueError("delivery_id values must be finite numeric values")
    if (numeric_ids < 1).any() or not np.equal(numeric_ids, np.floor(numeric_ids)).all():
        raise ValueError("delivery_id values must be positive integers")
    data["delivery_id"] = numeric_ids.astype(np.int64)
    available_ids = sorted(data["delivery_id"].unique())
    if delivery_id is None:
        if len(available_ids) != 1:
            raise ValueError("delivery_id is required when trajectory data has multiple deliveries")
        delivery_id = int(available_ids[0])
    data = data[data["delivery_id"] == delivery_id].copy()
    if data.empty:
        raise ValueError(f"delivery_id {delivery_id} was not found")

    frames = pd.to_numeric(data["frame"], errors="coerce")
    visible = pd.to_numeric(data["visible"], errors="coerce")
    if frames.isna().any() or not np.isfinite(frames).all():
        raise ValueError("frame values must be finite integers")
    if (frames < 0).any() or not np.equal(frames, np.floor(frames)).all():
        raise ValueError("frame values must be non-negative integers")
    if visible.isna().any() or not visible.isin((0, 1)).all():
        raise ValueError("visible values must be binary")

    data["frame"] = frames.astype(np.int64)
    data["visible"] = visible.astype(np.int8)
    data["x"] = pd.to_numeric(data["x"], errors="coerce")
    data["y"] = pd.to_numeric(data["y"], errors="coerce")
    if data["frame"].duplicated().any():
        raise ValueError(f"delivery_id {delivery_id} contains duplicate frame numbers")
    visible_rows = data["visible"] == 1
    visible_coordinates = data.loc[visible_rows, ["x", "y"]].to_numpy(dtype=float)
    if not np.isfinite(visible_coordinates).all():
        raise ValueError("visible detections must have finite x and y coordinates")

    return data.sort_values("frame").reset_index(drop=True), int(delivery_id)


def _visible_coordinate(
    row: Mapping[str, Any],
    width: int,
    height: int,
) -> np.ndarray | None:
    if int(row["visible"]) != 1:
        return None
    coordinate = np.asarray([row["x"], row["y"]], dtype=np.float64)
    if not np.isfinite(coordinate).all():
        raise ValueError("visible detections must have finite x and y coordinates")
    if (
        coordinate[0] < 0
        or coordinate[0] >= width
        or coordinate[1] < 0
        or coordinate[1] >= height
    ):
        raise ValueError("visible coordinates must be within the original video dimensions")
    return coordinate


def prepare_delivery_predictions(
    trajectory: TrajectorySource,
    predictors: Mapping[str, Predictor],
    *,
    width: int,
    height: int,
    delivery_id: int | None = None,
) -> Forecasts:
    """Prepare rolling forecasts from past-only 10-frame windows.

    Predictor values are trained PyTorch models or the string ``"baseline"``
    for the constant-velocity baseline. Actual future coordinates are attached
    after each prediction and never passed into a predictor.
    """
    if width < 2 or height < 2:
        raise ValueError("width and height must be at least 2")
    if not predictors:
        raise ValueError("at least one predictor is required")
    if any(not isinstance(name, str) or not name.strip() for name in predictors):
        raise ValueError("predictor names must be non-empty")
    if any(
        isinstance(predictor, str) and predictor.lower() != "baseline"
        for predictor in predictors.values()
    ):
        raise ValueError("predictor strings must use 'baseline' or be trained models")

    data, selected_delivery_id = _select_delivery(trajectory, delivery_id)
    frame_rows = {
        int(row["frame"]): row
        for row in data.to_dict(orient="records")
    }
    window_origins: list[int] = []
    window_coordinates: list[np.ndarray] = []
    window_masks: list[np.ndarray] = []

    for origin_frame in sorted(frame_rows):
        input_frames = np.arange(
            origin_frame - INPUT_LENGTH + 1,
            origin_frame + 1,
            dtype=np.int64,
        )
        if not all(int(frame) in frame_rows for frame in input_frames):
            continue

        input_coordinates = np.full((INPUT_LENGTH, 2), np.nan, dtype=np.float32)
        input_mask = np.zeros(INPUT_LENGTH, dtype=bool)
        for index, frame in enumerate(input_frames):
            coordinate = _visible_coordinate(
                frame_rows[int(frame)],
                width,
                height,
            )
            if coordinate is not None:
                input_coordinates[index] = coordinate
                input_mask[index] = True
        window_origins.append(int(origin_frame))
        window_coordinates.append(input_coordinates)
        window_masks.append(input_mask)

    if not window_origins:
        return {}

    origins = np.asarray(window_origins, dtype=np.int64)
    coordinates = np.stack(window_coordinates)
    masks = np.stack(window_masks)
    pixel_scale = np.asarray([width - 1, height - 1], dtype=np.float32)
    normalized_inputs = np.zeros_like(coordinates, dtype=np.float32)
    normalized_inputs[masks] = coordinates[masks] / pixel_scale
    predicted_by_model: dict[str, np.ndarray] = {}
    model_valid_rows: dict[str, np.ndarray] = {}

    for name, predictor in predictors.items():
        if isinstance(predictor, str):
            if predictor.lower() != "baseline":
                raise ValueError(
                    f"unsupported predictor string {predictor!r}; use 'baseline' "
                    "or pass a trained model"
                )
            valid_rows = masks.any(axis=1)
            predictions = np.full(
                (len(origins), PREDICTION_LENGTH, 2),
                np.nan,
                dtype=np.float32,
            )
            if valid_rows.any():
                predictions[valid_rows] = constant_velocity_baseline(
                    normalized_inputs[valid_rows],
                    masks[valid_rows],
                    prediction_length=PREDICTION_LENGTH,
                ) * pixel_scale
        else:
            predictions = predict_normalized_batch(
                predictor,
                normalized_inputs,
                masks,
            ) * pixel_scale
            valid_rows = np.ones(len(origins), dtype=bool)
        if predictions.shape != (len(origins), PREDICTION_LENGTH, 2):
            raise ValueError(
                f"predictor {name!r} must return shape "
                f"({len(origins)}, {PREDICTION_LENGTH}, 2)"
            )
        if not np.isfinite(predictions[valid_rows]).all():
            raise ValueError(f"predictor {name!r} returned non-finite coordinates")
        predicted_by_model[name] = predictions
        model_valid_rows[name] = valid_rows

    forecasts: Forecasts = {}
    for window_index, origin_frame in enumerate(origins):
        actual_frames = np.arange(
            origin_frame + 1,
            origin_frame + PREDICTION_LENGTH + 1,
            dtype=np.int64,
        )
        actual_coordinates = np.full(
            (PREDICTION_LENGTH, 2),
            np.nan,
            dtype=np.float32,
        )
        actual_mask = np.zeros(PREDICTION_LENGTH, dtype=bool)
        actual_frame_mask = np.zeros(PREDICTION_LENGTH, dtype=bool)
        for index, frame in enumerate(actual_frames):
            row = frame_rows.get(int(frame))
            if row is None:
                continue
            actual_frame_mask[index] = True
            coordinate = _visible_coordinate(row, width, height)
            if coordinate is not None:
                actual_coordinates[index] = coordinate
                actual_mask[index] = True

        model_forecasts: dict[str, ForecastRecord] = {}
        for name in predictors:
            if not model_valid_rows[name][window_index]:
                continue
            predicted_coordinates = predicted_by_model[name][window_index]
            prediction_error = None
            if actual_mask.any():
                prediction_error = compute_trajectory_metrics(
                    (actual_coordinates / pixel_scale)[None, ...],
                    (predicted_coordinates / pixel_scale)[None, ...],
                    actual_mask[None, :],
                    width=width,
                    height=height,
                )["ade"]

            model_forecasts[name] = {
                "delivery_id": selected_delivery_id,
                "model_name": name,
                "origin_frame": int(origin_frame),
                "input_frames": np.arange(
                    origin_frame - INPUT_LENGTH + 1,
                    origin_frame + 1,
                    dtype=np.int64,
                ),
                "input_coordinates": coordinates[window_index].copy(),
                "input_mask": masks[window_index].copy(),
                "predicted_frames": actual_frames.copy(),
                "predicted_coordinates": predicted_coordinates.copy(),
                "actual_frames": actual_frames.copy(),
                "actual_coordinates": actual_coordinates.copy(),
                "actual_mask": actual_mask.copy(),
                "actual_frame_mask": actual_frame_mask.copy(),
                "prediction_error_px": prediction_error,
                "video_width": width,
                "video_height": height,
            }
        if model_forecasts:
            forecasts[int(origin_frame)] = model_forecasts

    return forecasts


def _parse_point(value: Any) -> tuple[float, float] | None:
    if isinstance(value, Mapping):
        for x_key, y_key in (
            ("x", "y"),
            ("estimated_x", "estimated_y"),
            ("bounce_x", "bounce_y"),
        ):
            if x_key in value and y_key in value:
                if value[x_key] is None and value[y_key] is None:
                    return None
                if value[x_key] is None or value[y_key] is None:
                    raise ValueError("bounce point coordinates must be provided together")
                point = np.asarray([value[x_key], value[y_key]], dtype=np.float64)
                if np.isfinite(point).all():
                    return float(point[0]), float(point[1])
                raise ValueError("bounce point coordinates must be finite")
        for key in (
            "bounce_point",
            "estimated_bounce_point",
            "estimated_bounce",
            "estimated_coordinates",
            "coordinates",
            "bounce",
            "bounce_event",
            "bounce_events",
            "bounce_results",
            "results",
        ):
            if key in value:
                point = _parse_point(value[key])
                if point is not None:
                    return point
        return None
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 2 and all(np.isscalar(item) for item in value):
            point = np.asarray(value, dtype=np.float64)
            if np.isfinite(point).all():
                return float(point[0]), float(point[1])
            raise ValueError("bounce point coordinates must be finite")
        for item in value:
            point = _parse_point(item)
            if point is not None:
                return point
    return None


def _event_frame(value: Mapping[str, Any]) -> int | None:
    for key in ("frame", "bounce_frame", "frame_number"):
        if key in value and value[key] is not None:
            frame = float(value[key])
            if not math.isfinite(frame) or frame < 0 or not frame.is_integer():
                raise ValueError("bounce frame must be a non-negative integer")
            return int(frame)
    return None


def _parse_bounce_event(
    value: Any,
) -> tuple[tuple[float, float] | None, int | None]:
    if isinstance(value, Mapping):
        frame = _event_frame(value)
        point = _parse_point(value)
        if point is not None:
            return point, frame
        for key in (
            "bounce_event",
            "bounce_events",
            "bounce_results",
            "results",
        ):
            if key in value:
                point, nested_frame = _parse_bounce_event(value[key])
                if point is not None:
                    return point, frame if frame is not None else nested_frame
        return None, frame
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for item in value:
            point, frame = _parse_bounce_event(item)
            if point is not None:
                return point, frame
    return None, None


def load_bounce_event(
    bounce_results: Mapping[str, Any] | Sequence[Any] | str | Path | None,
    delivery_id: int,
    *,
    require_point: bool = True,
) -> tuple[tuple[float, float] | None, int | None]:
    if bounce_results is None:
        return None, None
    if isinstance(bounce_results, (str, Path)):
        bounce_path = Path(bounce_results)
        if not bounce_path.is_file():
            raise FileNotFoundError(f"bounce results file does not exist: {bounce_path}")
        with bounce_path.open(encoding="utf-8") as bounce_file:
            payload = json.load(bounce_file)
    else:
        payload = bounce_results

    if isinstance(payload, Mapping):
        for key in (str(delivery_id), f"delivery_{delivery_id}"):
            if key in payload:
                payload = payload[key]
                break
    if (
        isinstance(payload, Mapping)
        and "delivery_id" in payload
        and int(payload["delivery_id"]) != delivery_id
    ):
        raise ValueError(f"bounce results do not match delivery_id {delivery_id}")
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        matching = [
            item
            for item in payload
            if not isinstance(item, Mapping)
            or "delivery_id" not in item
            or int(item["delivery_id"]) == delivery_id
        ]
        payload = matching
    point, frame = _parse_bounce_event(payload)
    if point is None and require_point:
        raise ValueError(
            "bounce results must contain x/y, estimated_x/estimated_y, or "
            "bounce_point coordinates"
        )
    return point, frame


def _load_bounce_point(
    bounce_results: Mapping[str, Any] | Sequence[Any] | str | Path | None,
    delivery_id: int,
) -> tuple[float, float] | None:
    point, _ = load_bounce_event(bounce_results, delivery_id)
    return point


def _trajectory_bounce_frame(data: pd.DataFrame) -> int | None:
    if "bounce" not in data:
        return None
    bounce = pd.to_numeric(data["bounce"], errors="coerce")
    events = data.loc[bounce == 1, "frame"]
    return None if events.empty else int(events.min())


def _resolve_bounce_event(
    data: pd.DataFrame,
    *,
    delivery_id: int,
    width: int,
    height: int,
    bounce_point: Sequence[float] | None,
    bounce_frame: int | None,
    bounce_results: Mapping[str, Any] | Sequence[Any] | str | Path | None,
) -> tuple[tuple[float, float] | None, int | None]:
    result_point, result_frame = load_bounce_event(
        bounce_results,
        delivery_id,
        require_point=bounce_point is None,
    )
    if bounce_point is None:
        bounce_point = result_point
    if bounce_frame is None:
        bounce_frame = result_frame
    if bounce_frame is None:
        bounce_frame = _trajectory_bounce_frame(data)
    if bounce_frame is not None:
        frame = float(bounce_frame)
        if not math.isfinite(frame) or frame < 0 or not frame.is_integer():
            raise ValueError("bounce_frame must be a non-negative integer")
        bounce_frame = int(frame)
    return _validate_bounce_point(bounce_point, width, height), bounce_frame


def _validate_bounce_point(
    bounce_point: Sequence[float] | None,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    if bounce_point is None:
        return None
    point = np.asarray(bounce_point, dtype=np.float64)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("bounce_point must contain two finite pixel coordinates")
    if not (0 <= point[0] < width and 0 <= point[1] < height):
        raise ValueError("bounce_point must be within the original video dimensions")
    return float(point[0]), float(point[1])


def _coordinates_with_gaps(
    coordinates: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    result = np.asarray(coordinates, dtype=np.float64).copy()
    result[~np.asarray(mask, dtype=bool)] = np.nan
    return result


def _has_complete_horizon(
    forecast: ForecastRecord,
    origin_frame: int,
    frame_count: int,
) -> bool:
    actual_frames = np.asarray(forecast["actual_frames"], dtype=np.int64)
    if actual_frames.shape != (PREDICTION_LENGTH,):
        return False
    expected_frames = np.arange(
        origin_frame + 1,
        origin_frame + PREDICTION_LENGTH + 1,
        dtype=np.int64,
    )
    if not np.array_equal(actual_frames, expected_frames):
        return False
    frame_mask = np.asarray(
        forecast.get("actual_frame_mask", np.ones(PREDICTION_LENGTH)),
        dtype=bool,
    )
    return bool(
        frame_mask.shape == (PREDICTION_LENGTH,)
        and frame_mask.all()
        and (frame_count <= 0 or actual_frames[-1] < frame_count)
    )


def _select_comparison_origin(
    predictions: Forecasts,
    *,
    frame_count: int,
    origin_frame: int | None = None,
) -> int:
    if origin_frame is not None:
        if isinstance(origin_frame, bool) or not isinstance(origin_frame, (int, np.integer)):
            raise ValueError("origin_frame must be an integer")
        forecasts = predictions.get(int(origin_frame))
        if not forecasts or not any(
            _has_complete_horizon(forecast, int(origin_frame), frame_count)
            and np.asarray(forecast["actual_mask"], dtype=bool).any()
            for forecast in forecasts.values()
        ):
            raise ValueError(
                f"origin frame {origin_frame} must have a complete five-frame "
                "horizon and at least one visible future target"
            )
        return int(origin_frame)

    candidates: list[tuple[int, int]] = []
    for frame, forecasts in predictions.items():
        complete = [
            forecast
            for forecast in forecasts.values()
            if _has_complete_horizon(forecast, frame, frame_count)
        ]
        if complete:
            visible_targets = max(
                int(np.asarray(forecast["actual_mask"], dtype=bool).sum())
                for forecast in complete
            )
            if visible_targets:
                candidates.append((visible_targets, frame))
    if not candidates:
        raise ValueError(
            "no complete five-frame prediction horizon has visible future targets"
        )
    return max(candidates, key=lambda item: (item[0], -item[1]))[1]


def plot_model_comparison(
    predictions: Forecasts,
    output_path: str | Path,
    *,
    frame_number: int | None = None,
    video_frame: np.ndarray | None = None,
    width: int,
    height: int,
    bounce_point: tuple[float, float] | None = None,
) -> Path:
    """Save a side-by-side observed/predicted/actual plot for model forecasts."""
    import matplotlib.pyplot as plt

    if not predictions:
        raise ValueError("no prediction records are available to compare")
    if width < 2 or height < 2:
        raise ValueError("width and height must be at least 2")
    if frame_number is None:
        frame_number = max(predictions)
    if frame_number not in predictions:
        raise ValueError(f"no forecasts are available for frame {frame_number}")
    model_forecasts = predictions[frame_number]
    if not model_forecasts:
        raise ValueError(f"no model forecasts are available for frame {frame_number}")
    if len(model_forecasts) > 6:
        raise ValueError("the comparison plot supports at most six models")
    if video_frame is not None and video_frame.shape[:2] != (height, width):
        raise ValueError("video_frame dimensions do not match width and height")
    bounce_point = _validate_bounce_point(bounce_point, width, height)

    figure, axes = plt.subplots(
        2,
        3,
        figsize=(24, 16),
        squeeze=False,
    )
    for axis, (name, forecast) in zip(axes.flat, model_forecasts.items()):
        if video_frame is not None:
            axis.imshow(cv2.cvtColor(video_frame, cv2.COLOR_BGR2RGB))

        observed = _coordinates_with_gaps(
            forecast["input_coordinates"],
            forecast["input_mask"],
        )
        axis.plot(
            observed[:, 0],
            observed[:, 1],
            color="#008000",
            linewidth=2.5,
            marker="o",
            label="Observed",
        )

        visible_input_indices = np.flatnonzero(forecast["input_mask"])
        if visible_input_indices.size:
            last_visible = visible_input_indices[-1]
            prediction_path = np.vstack(
                (
                    forecast["input_coordinates"][last_visible],
                    forecast["predicted_coordinates"],
                )
            )
        else:
            prediction_path = forecast["predicted_coordinates"]
        axis.plot(
            prediction_path[:, 0],
            prediction_path[:, 1],
            color="#ff0000",
            linestyle="--",
            linewidth=2.5,
            marker="x",
            label="Predicted future",
        )

        actual = _coordinates_with_gaps(
            forecast["actual_coordinates"],
            forecast["actual_mask"],
        )
        if (
            len(visible_input_indices)
            and forecast["input_mask"][-1]
            and forecast["actual_mask"].any()
        ):
            actual = np.vstack((forecast["input_coordinates"][-1], actual))
        axis.plot(
            actual[:, 0],
            actual[:, 1],
            color="#0000ff",
            linewidth=2.5,
            marker="o",
            label="Actual future",
        )
        if bounce_point is not None:
            axis.scatter(
                [bounce_point[0]],
                [bounce_point[1]],
                color="#ffff00",
                edgecolors="black",
                marker="o",
                s=140,
                label="Estimated bounce",
                zorder=5,
            )

        error = forecast["prediction_error_px"]
        error_label = "N/A" if error is None else f"{error:.2f} px"
        axis.set_title(
            f"{name}\nOrigin {frame_number} | ADE {error_label}",
            fontsize=17,
            fontweight="bold",
        )
        axis.set_xlim(0, width - 1)
        axis.set_ylim(height - 1, 0)
        axis.set_xlabel("X (pixels)", fontsize=14)
        axis.set_ylabel("Y (pixels)", fontsize=14)
        axis.tick_params(axis="both", labelsize=12)
        axis.grid(alpha=0.2)
        if video_frame is None:
            axis.set_aspect("equal", adjustable="box")
        axis.legend(fontsize=11, loc="best")

    for axis in list(axes.flat)[len(model_forecasts) :]:
        axis.set_visible(False)
    figure.suptitle("Trajectory Model Comparison", fontsize=24, fontweight="bold")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)
    return output_path


def _draw_dashed_segment(
    frame: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    color: tuple[int, int, int],
    thickness: int = 2,
) -> None:
    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    distance = float(np.linalg.norm(end - start))
    if distance == 0:
        return
    dash_length = 9.0
    gap_length = 6.0
    direction = (end - start) / distance
    offset = 0.0
    while offset < distance:
        dash_end = min(offset + dash_length, distance)
        point_a = np.rint(start + direction * offset).astype(int)
        point_b = np.rint(start + direction * dash_end).astype(int)
        cv2.line(
            frame,
            tuple(point_a),
            tuple(point_b),
            color,
            thickness,
            cv2.LINE_AA,
        )
        offset += dash_length + gap_length


def _draw_solid_path(
    frame: np.ndarray,
    coordinates: np.ndarray,
    frames: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    *,
    thickness: int = 2,
    radius: int = 3,
) -> None:
    for index, point in enumerate(coordinates):
        if mask[index] and np.isfinite(point).all():
            cv2.circle(
                frame,
                tuple(np.rint(point).astype(int)),
                radius,
                color,
                -1,
                cv2.LINE_AA,
            )
    for index in range(len(coordinates) - 1):
        if (
            mask[index]
            and mask[index + 1]
            and frames[index + 1] == frames[index] + 1
        ):
            cv2.line(
                frame,
                tuple(np.rint(coordinates[index]).astype(int)),
                tuple(np.rint(coordinates[index + 1]).astype(int)),
                color,
                thickness,
                cv2.LINE_AA,
            )


def _draw_prediction(
    frame: np.ndarray,
    forecast: ForecastRecord,
) -> None:
    coordinates = forecast["predicted_coordinates"]
    visible_inputs = np.flatnonzero(forecast["input_mask"])
    if visible_inputs.size:
        start = forecast["input_coordinates"][visible_inputs[-1]]
        path = np.vstack((start, coordinates))
    else:
        path = coordinates
    for start, end in zip(path[:-1], path[1:]):
        _draw_dashed_segment(frame, start, end, PREDICTED_COLOR, thickness=3)
    for point in coordinates:
        cv2.circle(
            frame,
            tuple(np.rint(point).astype(int)),
            4,
            PREDICTED_COLOR,
            1,
            cv2.LINE_AA,
        )


def _draw_actual_future(
    frame: np.ndarray,
    forecast: ForecastRecord,
) -> None:
    coordinates = forecast["actual_coordinates"]
    frames = forecast["actual_frames"]
    mask = forecast["actual_mask"].copy()
    visible_input = bool(forecast["input_mask"][-1])
    if visible_input and forecast["actual_mask"].any():
        coordinates = np.vstack((forecast["input_coordinates"][-1], coordinates))
        frames = np.concatenate(([forecast["origin_frame"]], frames))
        mask = np.concatenate(([True], mask))
    _draw_solid_path(
        frame,
        coordinates,
        frames,
        mask,
        ACTUAL_COLOR,
        thickness=2,
        radius=3,
    )


def _draw_bounce_marker(
    frame: np.ndarray,
    bounce_point: tuple[float, float] | None,
) -> None:
    if bounce_point is None:
        return
    x, y = np.rint(bounce_point).astype(int)
    height, width = frame.shape[:2]
    if 0 <= x < width and 0 <= y < height:
        cv2.drawMarker(
            frame,
            (x, y),
            BOUNCE_COLOR,
            markerType=cv2.MARKER_TILTED_CROSS,
            markerSize=16,
            thickness=3,
            line_type=cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Estimated bounce",
            (min(x + 10, width - 150), max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            BOUNCE_COLOR,
            2,
            cv2.LINE_AA,
        )


def _draw_label(
    frame: np.ndarray,
    model_name: str,
    frame_number: int,
    forecast: ForecastRecord | None,
) -> None:
    error = None if forecast is None else forecast["prediction_error_px"]
    error_label = "N/A" if error is None else f"{error:.2f} px"
    lines = (
        f"Model: {model_name}",
        f"Frame: {frame_number}",
        f"Prediction error: {error_label}",
    )
    for index, text in enumerate(lines):
        origin = (12, 24 + index * 24)
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )


def _video_metadata(video_path: str | Path) -> tuple[int, int, float, int]:
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"video does not exist: {video_path}")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"could not open video: {video_path}")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if width < 2 or height < 2 or not math.isfinite(fps) or fps <= 0:
        raise ValueError(f"video has invalid dimensions or FPS: {video_path}")
    return width, height, fps, frame_count


def _read_video_frame(video_path: str | Path, frame_number: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"could not open video: {video_path}")
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame = capture.read()
        if not success:
            raise ValueError(f"could not read frame {frame_number} from {video_path}")
        return frame
    finally:
        capture.release()


def _validate_slow_motion_factor(slow_motion_factor: float) -> None:
    if not math.isfinite(slow_motion_factor) or not 1 <= slow_motion_factor <= 8:
        raise ValueError("slow_motion_factor must be finite and between 1 and 8")


def _encode_h264_mp4(
    output_path: Path,
    *,
    width: int,
    height: int,
    fps: float,
    frames: Iterable[np.ndarray],
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError(
            "FFmpeg is required for H.264 MP4 export; install FFmpeg and add it to PATH"
        )
    if width % 2 or height % 2:
        raise ValueError("H.264 yuv420p export requires even video dimensions")

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        "bgr24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        f"{fps:.8f}",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as error_log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=error_log,
        )
        frame_count = 0
        try:
            if process.stdin is None:
                raise RuntimeError("could not open FFmpeg input stream")
            try:
                for frame in frames:
                    if frame.shape != (height, width, 3):
                        raise ValueError(
                            "encoded frames must match source video dimensions"
                        )
                    process.stdin.write(np.ascontiguousarray(frame).tobytes())
                    frame_count += 1
                process.stdin.close()
            except (BrokenPipeError, OSError) as error:
                process.wait()
                error_log.seek(0)
                details = error_log.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"FFmpeg stopped accepting frames: {details or error}"
                ) from error
            return_code = process.wait()
            if return_code != 0:
                error_log.seek(0)
                details = error_log.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"FFmpeg H.264 encoding failed with exit code {return_code}: "
                    f"{details}"
                )
            if frame_count == 0:
                raise ValueError("video contains no decodable frames")
            if not output_path.is_file() or output_path.stat().st_size == 0:
                raise RuntimeError(f"FFmpeg did not create an MP4 file: {output_path}")
        except Exception:
            if process.stdin is not None and not process.stdin.closed:
                try:
                    process.stdin.close()
                except OSError:
                    pass
            if process.poll() is None:
                process.terminate()
            process.wait()
            output_path.unlink(missing_ok=True)
            raise


def annotate_trajectory_video(
    video_path: str | Path,
    trajectory: TrajectorySource,
    predictions: Forecasts,
    output_path: str | Path,
    *,
    model_name: str,
    delivery_id: int | None = None,
    bounce_point: tuple[float, float] | None = None,
    bounce_frame: int | None = None,
    bounce_results: Mapping[str, Any] | Sequence[Any] | str | Path | None = None,
    slow_motion_factor: float = 1.0,
) -> Path:
    """Render one selected model over the original video as an MP4.

    Each displayed forecast is paired with its actual five-frame horizon only
    after that horizon has played. The actual future is visualization-only and
    is never supplied to prediction.
    """
    _validate_slow_motion_factor(slow_motion_factor)
    output_path = Path(output_path)
    if output_path.suffix.lower() != ".mp4":
        raise ValueError("annotated video output path must use the .mp4 extension")
    if not predictions:
        raise ValueError("no prediction records are available for video annotation")

    width, height, source_fps, _ = _video_metadata(video_path)
    data, selected_delivery_id = _select_delivery(trajectory, delivery_id)
    bounce_point, bounce_frame = _resolve_bounce_event(
        data,
        delivery_id=selected_delivery_id,
        width=width,
        height=height,
        bounce_point=bounce_point,
        bounce_frame=bounce_frame,
        bounce_results=bounce_results,
    )
    forecast_delivery_ids = {
        forecast["delivery_id"]
        for frame_models in predictions.values()
        for forecast in frame_models.values()
    }
    if forecast_delivery_ids != {selected_delivery_id}:
        raise ValueError("prediction records do not match the selected delivery")
    for frame_models in predictions.values():
        for forecast in frame_models.values():
            if forecast["video_width"] != width or forecast["video_height"] != height:
                raise ValueError("prediction dimensions do not match the source video")
    if not any(model_name in row for row in predictions.values()):
        raise ValueError(f"model {model_name!r} has no forecasts for this delivery")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"could not open video: {video_path}")

    def annotated_frames():
        frame_number = 0
        while True:
            success, frame = capture.read()
            if not success:
                break
            if frame.shape[:2] != (height, width):
                raise ValueError("source video dimensions changed during decoding")

            matured_origin = frame_number - PREDICTION_LENGTH
            forecast = predictions.get(matured_origin, {}).get(model_name)
            if forecast is not None:
                observed_coordinates = _coordinates_with_gaps(
                    forecast["input_coordinates"],
                    forecast["input_mask"],
                )
                _draw_solid_path(
                    frame,
                    observed_coordinates,
                    forecast["input_frames"],
                    forecast["input_mask"],
                    OBSERVED_COLOR,
                    thickness=3,
                    radius=4,
                )
                _draw_prediction(frame, forecast)
                _draw_actual_future(frame, forecast)
            else:
                current_history = data[
                    (data["frame"] <= frame_number)
                    & (data["frame"] >= frame_number - INPUT_LENGTH + 1)
                ]
                history_coordinates = current_history[["x", "y"]].to_numpy(dtype=float)
                history_mask = (
                    current_history["visible"].to_numpy(dtype=bool)
                    & np.isfinite(history_coordinates).all(axis=1)
                )
                history_coordinates = _coordinates_with_gaps(
                    history_coordinates,
                    history_mask,
                )
                _draw_solid_path(
                    frame,
                    history_coordinates,
                    current_history["frame"].to_numpy(dtype=np.int64),
                    history_mask,
                    OBSERVED_COLOR,
                    thickness=3,
                    radius=4,
                )

            available_bounce = (
                bounce_point
                if bounce_frame is not None and frame_number >= bounce_frame
                else None
            )
            _draw_bounce_marker(frame, available_bounce)
            _draw_label(frame, model_name, frame_number, forecast)
            yield frame
            frame_number += 1

    try:
        _encode_h264_mp4(
            output_path,
            width=width,
            height=height,
            fps=source_fps / slow_motion_factor,
            frames=annotated_frames(),
        )
    finally:
        capture.release()

    return output_path


def visualize_delivery(
    video_path: str | Path,
    trajectory: TrajectorySource,
    predictors: Mapping[str, Predictor],
    output_dir: str | Path,
    *,
    delivery_id: int | None = None,
    model_name: str | None = None,
    comparison_frame: int | None = None,
    origin_frame: int | None = None,
    bounce_point: tuple[float, float] | None = None,
    bounce_frame: int | None = None,
    bounce_results: Mapping[str, Any] | Sequence[Any] | str | Path | None = None,
    slow_motion_factor: float = 1.0,
) -> dict[str, Any]:
    """Create an annotated MP4 and a side-by-side plot for one delivery."""
    _validate_slow_motion_factor(slow_motion_factor)
    width, height, _, video_frame_count = _video_metadata(video_path)
    data, selected_delivery_id = _select_delivery(trajectory, delivery_id)
    forecasts = prepare_delivery_predictions(
        data,
        predictors,
        width=width,
        height=height,
        delivery_id=selected_delivery_id,
    )
    if not forecasts:
        raise ValueError(
            f"delivery {selected_delivery_id} has no complete 10-frame input windows"
        )
    model_name = model_name or next(iter(predictors))
    if not any(model_name in row for row in forecasts.values()):
        raise ValueError(f"model {model_name!r} has no forecasts for this delivery")
    bounce_point, bounce_frame = _resolve_bounce_event(
        data,
        delivery_id=selected_delivery_id,
        width=width,
        height=height,
        bounce_point=bounce_point,
        bounce_frame=bounce_frame,
        bounce_results=bounce_results,
    )
    if (
        comparison_frame is not None
        and origin_frame is not None
        and comparison_frame != origin_frame
    ):
        raise ValueError("comparison_frame and origin_frame must match when both are set")
    requested_origin = origin_frame if origin_frame is not None else comparison_frame
    selected_origin = _select_comparison_origin(
        forecasts,
        frame_count=video_frame_count,
        origin_frame=requested_origin,
    )
    comparison_image = _read_video_frame(video_path, selected_origin)
    comparison_bounce = (
        bounce_point
        if bounce_point is not None
        and bounce_frame is not None
        and selected_origin >= bounce_frame
        else None
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    safe_model_name = re.sub(r"[^A-Za-z0-9_-]+", "_", model_name).strip("_")
    stem = f"delivery_{selected_delivery_id:02d}_{safe_model_name}"
    comparison_path = output_dir / f"{stem}_comparison.png"
    video_output_path = output_dir / f"{stem}_annotated.mp4"

    plot_model_comparison(
        forecasts,
        comparison_path,
        frame_number=selected_origin,
        video_frame=comparison_image,
        width=width,
        height=height,
        bounce_point=comparison_bounce,
    )
    annotate_trajectory_video(
        video_path,
        data,
        forecasts,
        video_output_path,
        model_name=model_name,
        delivery_id=selected_delivery_id,
        bounce_point=bounce_point,
        bounce_frame=bounce_frame,
        slow_motion_factor=slow_motion_factor,
    )
    return {
        "delivery_id": selected_delivery_id,
        "model_name": model_name,
        "origin_frame": selected_origin,
        "comparison_frame": selected_origin,
        "bounce_point": bounce_point,
        "bounce_frame": bounce_frame,
        "annotated_video": video_output_path,
        "comparison_plot": comparison_path,
        "prediction_records": forecasts,
    }
