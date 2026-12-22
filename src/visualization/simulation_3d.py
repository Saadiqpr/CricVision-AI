"""Illustrative Plotly 3D cricket-pitch trajectory simulation."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

PITCH_LENGTH_M = 20.12
PITCH_WIDTH_M = 3.66
ILLUSTRATIVE_BALL_HEIGHT = 3.0
WICKET_HEIGHT_M = 0.71


def _coordinates(value: Any, name: str, *, length: int | None = None) -> np.ndarray:
    coordinates = np.asarray(value, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError(f"{name} must have shape (frames, 2)")
    if length is not None and len(coordinates) != length:
        raise ValueError(f"{name} must contain {length} coordinate pairs")
    if not np.isfinite(coordinates).all():
        raise ValueError(f"{name} must contain only finite coordinates")
    return coordinates


def _xyz(coordinates: np.ndarray, depth: np.ndarray) -> tuple[list[float], list[float], list[float]]:
    x = (coordinates[:, 0] - 0.5) * PITCH_WIDTH_M
    y = (1.0 - coordinates[:, 1]) * ILLUSTRATIVE_BALL_HEIGHT
    return x.tolist(), y.tolist(), depth.tolist()


def _line_trace(
    x: list[float | None],
    y: list[float | None],
    z: list[float | None],
    *,
    name: str,
    color: str,
    width: int = 5,
) -> go.Scatter3d:
    return go.Scatter3d(
        x=x,
        y=y,
        z=z,
        mode="lines+markers",
        name=name,
        line={"color": color, "width": width, "dash": "dash" if name == "Predicted" else "solid"},
        marker={"color": color, "size": 3},
        connectgaps=False,
    )


def build_trajectory_3d_figure(
    observed_coordinates: Any,
    observed_mask: Any,
    predicted_coordinates: Any,
    *,
    observed_frames: Any | None = None,
    predicted_frames: Any | None = None,
    bounce_point: tuple[float, float] | None = None,
    bounce_frame: int | None = None,
    delivery_id: int | str | None = None,
    model_name: str = "Model",
) -> go.Figure:
    """Create an animated 3D view from normalized image-space coordinates.

    The horizontal position and height are mapped from normalized image
    coordinates. Depth is distributed along the pitch solely for illustration;
    it is not calibrated from camera geometry.
    """
    observed_values = np.asarray(observed_coordinates, dtype=np.float64)
    if observed_values.ndim != 2 or observed_values.shape[1] != 2:
        raise ValueError("observed_coordinates must have shape (frames, 2)")
    if len(observed_values) == 0:
        raise ValueError("observed_coordinates must contain at least one frame")
    mask = np.asarray(observed_mask, dtype=bool)
    if mask.ndim != 1 or len(mask) != len(observed_values):
        raise ValueError("observed_mask must contain one value per observed frame")
    if not np.isfinite(observed_values[mask]).all():
        raise ValueError("visible observed_coordinates must be finite")
    observed = np.zeros_like(observed_values)
    observed[mask] = observed_values[mask]
    predicted = _coordinates(predicted_coordinates, "predicted_coordinates")
    if len(predicted) == 0:
        raise ValueError("predicted_coordinates must contain at least one future point")

    history_frames = (
        np.arange(len(observed), dtype=np.int64)
        if observed_frames is None
        else np.asarray(observed_frames, dtype=np.int64)
    )
    future_frames = (
        np.arange(len(observed), len(observed) + len(predicted), dtype=np.int64)
        if predicted_frames is None
        else np.asarray(predicted_frames, dtype=np.int64)
    )
    if history_frames.shape != (len(observed),):
        raise ValueError("observed_frames must contain one frame number per observation")
    if future_frames.shape != (len(predicted),):
        raise ValueError("predicted_frames must contain one frame number per prediction")
    all_frames = np.concatenate((history_frames, future_frames))
    if np.any(np.diff(all_frames) < 0):
        raise ValueError("observed_frames and predicted_frames must be chronological")

    path_count = len(observed) + len(predicted)
    depths = np.linspace(0.0, PITCH_LENGTH_M, path_count)
    history_depth = depths[: len(observed)]
    future_depth = depths[len(observed) :]
    obs_x, obs_y, obs_z = _xyz(observed, history_depth)
    pred_x, pred_y, pred_z = _xyz(predicted, future_depth)
    obs_x = [x if visible else None for x, visible in zip(obs_x, mask)]
    obs_y = [y if visible else None for y, visible in zip(obs_y, mask)]
    obs_z = [z if visible else None for z, visible in zip(obs_z, mask)]
    pred_x_full: list[float | None] = list(pred_x)
    pred_y_full: list[float | None] = list(pred_y)
    pred_z_full: list[float | None] = list(pred_z)

    figure = go.Figure()
    half_width = PITCH_WIDTH_M / 2
    figure.add_trace(
        go.Scatter3d(
            x=[-half_width, half_width, half_width, -half_width, -half_width],
            y=[0, 0, 0, 0, 0],
            z=[0, 0, PITCH_LENGTH_M, PITCH_LENGTH_M, 0],
            mode="lines",
            name="Pitch boundary",
            line={"color": "#90a4ae", "width": 3},
            showlegend=False,
        )
    )
    crease_x: list[float | None] = []
    crease_y: list[float | None] = []
    crease_z: list[float | None] = []
    stumps_x: list[float | None] = []
    stumps_y: list[float | None] = []
    stumps_z: list[float | None] = []
    stump_spacing = 0.0762
    for end_z in (0.0, PITCH_LENGTH_M):
        crease_x.extend([-half_width, half_width, None])
        crease_y.extend([0, 0, None])
        crease_z.extend([end_z, end_z, None])
        for stump_index in (-1, 0, 1):
            stump_x = stump_index * stump_spacing
            stumps_x.extend([stump_x, stump_x, None])
            stumps_y.extend([0, WICKET_HEIGHT_M, None])
            stumps_z.extend([end_z, end_z, None])
    figure.add_trace(
        go.Scatter3d(
            x=crease_x,
            y=crease_y,
            z=crease_z,
            mode="lines",
            name="Creases",
            line={"color": "#d9e2e8", "width": 3, "dash": "dot"},
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=stumps_x,
            y=stumps_y,
            z=stumps_z,
            mode="lines",
            name="Stumps at both ends",
            line={"color": "#f2f5f7", "width": 8},
        )
    )
    observed_trace = len(figure.data)
    figure.add_trace(
        _line_trace(obs_x, obs_y, obs_z, name="Observed", color="#12c98a")
    )
    predicted_trace = len(figure.data)
    figure.add_trace(
        _line_trace(pred_x_full, pred_y_full, pred_z_full, name="Predicted", color="#ef5350")
    )

    bounce_trace = len(figure.data)
    empty_bounce: tuple[list[float], list[float], list[float]] = ([], [], [])
    if bounce_point is None or bounce_frame is None:
        bounce_location = empty_bounce
    else:
        bounce_coordinates = _coordinates([bounce_point], "bounce_point", length=1)
        bx = float((bounce_coordinates[0, 0] - 0.5) * PITCH_WIDTH_M)
        by = float((1.0 - bounce_coordinates[0, 1]) * ILLUSTRATIVE_BALL_HEIGHT)
        bounce_depth = float(
            np.interp(
                int(bounce_frame),
                all_frames,
                depths,
            )
        )
        bounce_location = ([bx], [by], [bounce_depth])
    bounce_xyz = (
        bounce_location
        if bounce_frame is not None and int(bounce_frame) <= int(history_frames[-1])
        else empty_bounce
    )
    figure.add_trace(
        go.Scatter3d(
            x=bounce_xyz[0],
            y=bounce_xyz[1],
            z=bounce_xyz[2],
            mode="markers",
            name="Estimated bounce",
            marker={"color": "#ffd54f", "size": 9, "symbol": "diamond"},
        )
    )
    ball_trace = len(figure.data)
    figure.add_trace(
        go.Scatter3d(
            x=[],
            y=[],
            z=[],
            mode="markers",
            name="Replay ball",
            marker={"color": "#ffffff", "size": 7, "line": {"color": "#17212b", "width": 1}},
            showlegend=False,
        )
    )

    animation_frames: list[go.Frame] = []
    for step in range(path_count):
        visible_history = [
            value if index <= step else None
            for index, value in enumerate(obs_x)
        ]
        visible_history_y = [
            value if index <= step else None
            for index, value in enumerate(obs_y)
        ]
        visible_history_z = [
            value if index <= step else None
            for index, value in enumerate(obs_z)
        ]
        prediction_count = max(0, step - len(observed) + 1)
        visible_prediction = [
            value if index < prediction_count else None
            for index, value in enumerate(pred_x_full)
        ]
        visible_prediction_y = [
            value if index < prediction_count else None
            for index, value in enumerate(pred_y_full)
        ]
        visible_prediction_z = [
            value if index < prediction_count else None
            for index, value in enumerate(pred_z_full)
        ]
        if step < len(observed):
            current_frame = int(history_frames[step])
            ball_values = (
                [obs_x[step]],
                [obs_y[step]],
                [obs_z[step]],
            ) if mask[step] else ([], [], [])
        else:
            prediction_index = step - len(observed)
            current_frame = int(future_frames[prediction_index])
            ball_values = (
                [pred_x[prediction_index]],
                [pred_y[prediction_index]],
                [pred_z[prediction_index]],
            )
        bounce_values = bounce_location if (
            bounce_point is not None
            and bounce_frame is not None
            and current_frame >= int(bounce_frame)
        ) else empty_bounce
        animation_frames.append(
            go.Frame(
                name=f"step-{step + 1}",
                data=[
                    _line_trace(
                        visible_history,
                        visible_history_y,
                        visible_history_z,
                        name="Observed",
                        color="#12c98a",
                    ),
                    _line_trace(
                        visible_prediction,
                        visible_prediction_y,
                        visible_prediction_z,
                        name="Predicted",
                        color="#ef5350",
                    ),
                    go.Scatter3d(
                        x=bounce_values[0],
                        y=bounce_values[1],
                        z=bounce_values[2],
                        mode="markers",
                        name="Estimated bounce",
                        marker={"color": "#ffd54f", "size": 9, "symbol": "diamond"},
                    ),
                    go.Scatter3d(
                        x=ball_values[0],
                        y=ball_values[1],
                        z=ball_values[2],
                        mode="markers",
                        name="Replay ball",
                        marker={"color": "#ffffff", "size": 7},
                        showlegend=False,
                    ),
                ],
                traces=[observed_trace, predicted_trace, bounce_trace, ball_trace],
            )
        )
    figure.frames = animation_frames
    figure.update_layout(
        title=(
            f"Delivery {delivery_id} — {model_name}<br>"
            "<sup>Approximate 3D simulation; depth is illustrative and not physically calibrated</sup>"
        ),
        template="plotly_dark",
        paper_bgcolor="#101f30",
        plot_bgcolor="#101f30",
        margin={"l": 10, "r": 10, "t": 70, "b": 10},
        scene={
            "xaxis_title": "Lateral position (illustrative)",
            "yaxis_title": "Ball height (illustrative)",
            "zaxis_title": "Pitch depth (m; illustrative)",
            "xaxis": {"range": [-half_width - 0.5, half_width + 0.5]},
            "yaxis": {"range": [0, ILLUSTRATIVE_BALL_HEIGHT + 0.5]},
            "zaxis": {"range": [0, PITCH_LENGTH_M]},
            "aspectmode": "manual",
            "aspectratio": {"x": 1, "y": 0.65, "z": 2.4},
            "camera": {"eye": {"x": 1.6, "y": 1.35, "z": 1.5}},
        },
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.02,
                "y": 1.04,
                "buttons": [
                    {
                        "label": "▶ Replay",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {"duration": 250, "redraw": True},
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Pause",
                        "method": "animate",
                        "args": [
                            [None],
                            {
                                "frame": {"duration": 0, "redraw": False},
                                "mode": "immediate",
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                ],
            }
        ],
    )
    return figure
