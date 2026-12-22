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


def _cylinder_trace(
    start: tuple[float, float, float],
    end: tuple[float, float, float],
    radius: float,
    *,
    name: str,
    color: str,
) -> go.Mesh3d:
    start_point = np.asarray(start, dtype=np.float64)
    end_point = np.asarray(end, dtype=np.float64)
    direction = end_point - start_point
    direction /= np.linalg.norm(direction)
    reference = np.array([0.0, 1.0, 0.0])
    if abs(float(direction @ reference)) > 0.95:
        reference = np.array([1.0, 0.0, 0.0])
    axis_a = np.cross(direction, reference)
    axis_a /= np.linalg.norm(axis_a)
    axis_b = np.cross(direction, axis_a)
    angles = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    ring = [
        radius * (np.cos(angle) * axis_a + np.sin(angle) * axis_b)
        for angle in angles
    ]
    vertices = [start_point + offset for offset in ring]
    vertices.extend(end_point + offset for offset in ring)
    size = len(ring)
    first_faces: list[int] = []
    second_faces: list[int] = []
    third_faces: list[int] = []
    for index in range(size):
        following = (index + 1) % size
        first_faces.extend((index, following))
        second_faces.extend((following, following + size))
        third_faces.extend((index + size, index + size))
    return go.Mesh3d(
        x=[float(point[0]) for point in vertices],
        y=[float(point[1]) for point in vertices],
        z=[float(point[2]) for point in vertices],
        i=first_faces,
        j=second_faces,
        k=third_faces,
        color=color,
        name=name,
        flatshading=True,
        lighting={"ambient": 0.6, "diffuse": 0.8, "specular": 0.3, "roughness": 0.45},
        showscale=False,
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
    slow_motion_factor: float = 5.0,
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
    if not np.isfinite(slow_motion_factor) or not 1.0 <= slow_motion_factor <= 8.0:
        raise ValueError("slow_motion_factor must be between 1 and 8")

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
    field_half_width = 17.0
    field_near, field_far = -8.0, PITCH_LENGTH_M + 8.0
    figure.add_trace(
        go.Mesh3d(
            x=[-field_half_width, field_half_width, field_half_width, -field_half_width],
            y=[-0.01] * 4,
            z=[field_near, field_near, field_far, field_far],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#28764D",
            name="Cricket field",
            flatshading=True,
            lighting={"ambient": 0.8, "diffuse": 0.35},
            showscale=False,
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Mesh3d(
            x=[-half_width, half_width, half_width, -half_width],
            y=[0.015] * 4,
            z=[0, 0, PITCH_LENGTH_M, PITCH_LENGTH_M],
            i=[0, 0],
            j=[1, 2],
            k=[2, 3],
            color="#987049",
            name="Pitch",
            flatshading=True,
            lighting={"ambient": 0.72, "diffuse": 0.5},
            showscale=False,
            hoverinfo="skip",
        )
    )
    crease_x: list[float | None] = []
    crease_y: list[float | None] = []
    crease_z: list[float | None] = []
    stump_spacing = 0.0762
    stump_traces: list[go.Mesh3d] = []
    bail_traces: list[go.Mesh3d] = []
    for end_z in (0.25, PITCH_LENGTH_M - 0.25):
        crease_x.extend([-half_width, half_width, None])
        crease_y.extend([0.03, 0.03, None])
        crease_z.extend([end_z - 1.22, end_z - 1.22, None])
        crease_x.extend([-half_width, half_width, None])
        crease_y.extend([0.03, 0.03, None])
        crease_z.extend([end_z + 1.22, end_z + 1.22, None])
        for stump_index in (-1, 0, 1):
            stump_x = stump_index * stump_spacing
            stump_traces.append(
                _cylinder_trace(
                    (stump_x, 0.02, end_z),
                    (stump_x, WICKET_HEIGHT_M, end_z),
                    0.021,
                    name="Wooden stump",
                    color="#D29A55",
                )
            )
        for bail_offset in (-0.0381, 0.0381):
            bail_traces.append(
                _cylinder_trace(
                    (bail_offset - 0.0381, WICKET_HEIGHT_M + 0.018, end_z),
                    (bail_offset + 0.0381, WICKET_HEIGHT_M + 0.018, end_z),
                    0.017,
                    name="Wooden bail",
                    color="#E5B86A",
                )
            )
    figure.add_trace(
        go.Scatter3d(
            x=crease_x,
            y=crease_y,
            z=crease_z,
            mode="lines",
            name="White crease markings",
            line={"color": "#F8FAFC", "width": 5},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter3d(
            x=[None],
            y=[None],
            z=[None],
            mode="markers",
            name="Stumps at both ends",
            marker={"color": "#D29A55", "size": 7},
        )
    )
    for trace in stump_traces + bail_traces:
        trace.showlegend = False
        figure.add_trace(trace)
    observed_trace = len(figure.data)
    figure.add_trace(
        _line_trace(obs_x, obs_y, obs_z, name="Observed", color="#00D4A0")
    )
    predicted_trace = len(figure.data)
    figure.add_trace(
        _line_trace(pred_x_full, pred_y_full, pred_z_full, name="Predicted", color="#FF4D67")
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
            marker={"color": "#FFB020", "size": 9, "symbol": "diamond"},
        )
    )
    ball_trace = len(figure.data)
    first_visible = np.flatnonzero(mask)
    first_point = (
        (obs_x[int(first_visible[0])], obs_y[int(first_visible[0])], obs_z[int(first_visible[0])])
        if first_visible.size
        else (pred_x[0], pred_y[0], pred_z[0])
    )
    figure.add_trace(
        go.Scatter3d(
            x=[first_point[0]],
            y=[first_point[1]],
            z=[first_point[2]],
            mode="markers",
            name="Replay ball",
            marker={
                "color": "#FF4D67",
                "size": 10,
                "line": {"color": "#7f1d36", "width": 1},
            },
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
                        color="#00D4A0",
                    ),
                    _line_trace(
                        visible_prediction,
                        visible_prediction_y,
                        visible_prediction_z,
                        name="Predicted",
                        color="#FF4D67",
                    ),
                    go.Scatter3d(
                        x=bounce_values[0],
                        y=bounce_values[1],
                        z=bounce_values[2],
                        mode="markers",
                        name="Estimated bounce",
                        marker={"color": "#FFB020", "size": 9, "symbol": "diamond"},
                    ),
                    go.Scatter3d(
                        x=ball_values[0],
                        y=ball_values[1],
                        z=ball_values[2],
                        mode="markers",
                        name="Replay ball",
                        marker={
                            "color": "#FF4D67",
                            "size": 10,
                            "line": {"color": "#7f1d36", "width": 1},
                        },
                        showlegend=False,
                    ),
                ],
                traces=[observed_trace, predicted_trace, bounce_trace, ball_trace],
            )
        )
    figure.frames = animation_frames
    figure.update_layout(
        title=(
            f"Delivery {delivery_id} · {model_name}<br>"
            "<sup>Approximate 3D reconstruction; depth is illustrative and not physically calibrated</sup>"
        ),
        template="plotly_dark",
        paper_bgcolor="#07111F",
        plot_bgcolor="#07111F",
        height=600,
        margin={"l": 4, "r": 4, "t": 58, "b": 4},
        legend={
            "orientation": "h",
            "y": -0.02,
            "font": {"color": "#F1F5F9", "size": 11},
        },
        scene={
            "xaxis": {
                "range": [-field_half_width, field_half_width],
                "visible": False,
                "showbackground": False,
                "showgrid": False,
                "zeroline": False,
            },
            "yaxis": {
                "range": [0, ILLUSTRATIVE_BALL_HEIGHT + 0.5],
                "visible": False,
                "showbackground": False,
                "showgrid": False,
                "zeroline": False,
            },
            "zaxis": {
                "range": [field_near, field_far],
                "visible": False,
                "showbackground": False,
                "showgrid": False,
                "zeroline": False,
            },
            "aspectmode": "manual",
            "aspectratio": {"x": 1.35, "y": 0.52, "z": 2.4},
            "camera": {"eye": {"x": 1.2, "y": 0.78, "z": 1.4}},
        },
        updatemenus=[
            {
                "type": "buttons",
                "showactive": False,
                "x": 0.01,
                "y": 1.12,
                "buttons": [
                    {
                        "label": "Play",
                        "method": "animate",
                        "args": [
                            None,
                            {
                                "frame": {
                                    "duration": int(40 * slow_motion_factor),
                                    "redraw": True,
                                },
                                "fromcurrent": True,
                                "transition": {"duration": 0},
                            },
                        ],
                    },
                    {
                        "label": "Replay",
                        "method": "animate",
                        "args": [
                            [frame.name for frame in animation_frames],
                            {
                                "frame": {
                                    "duration": int(40 * slow_motion_factor),
                                    "redraw": True,
                                },
                                "fromcurrent": False,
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
            },
            {
                "type": "dropdown",
                "showactive": True,
                "x": 0.99,
                "y": 1.12,
                "xanchor": "right",
                "buttons": [
                    {
                        "label": "Bowler camera",
                        "method": "relayout",
                        "args": [
                            {"scene.camera": {"eye": {"x": 0.0, "y": 0.9, "z": -2.4}}}
                        ],
                    },
                    {
                        "label": "Batsman camera",
                        "method": "relayout",
                        "args": [
                            {"scene.camera": {"eye": {"x": 0.0, "y": 0.9, "z": 2.4}}}
                        ],
                    },
                    {
                        "label": "Side camera",
                        "method": "relayout",
                        "args": [
                            {"scene.camera": {"eye": {"x": 2.5, "y": 0.8, "z": 0.0}}}
                        ],
                    },
                    {
                        "label": "Top camera",
                        "method": "relayout",
                        "args": [
                            {"scene.camera": {"eye": {"x": 0.0, "y": 3.2, "z": 0.05}}}
                        ],
                    },
                ],
            },
        ],
    )
    return figure
