"""Experimental, image-space LBW geometry visualization."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

DISCLAIMER = (
    "Illustrative LBW simulation only. This is not an official decision, "
    "and the image-space wicket geometry is not calibrated."
)


def _front_view(
    stump_alignment: float,
    wicket_width: float,
    wicket_top: float,
    wicket_bottom: float,
    status_text: str,
) -> go.Figure:
    figure = go.Figure()
    left = max(0.0, stump_alignment - wicket_width / 2)
    right = min(1.0, stump_alignment + wicket_width / 2)
    figure.add_shape(
        type="rect",
        x0=0,
        x1=1,
        y0=0,
        y1=1,
        fillcolor="#286846",
        line={"width": 0},
        layer="below",
    )
    figure.add_shape(
        type="rect",
        x0=max(0.05, stump_alignment - 0.2),
        x1=min(0.95, stump_alignment + 0.2),
        y0=0.08,
        y1=0.94,
        fillcolor="#83603F",
        line={"color": "#A9845C", "width": 1},
        layer="below",
    )
    figure.add_shape(
        type="rect",
        x0=left,
        x1=right,
        y0=wicket_top,
        y1=wicket_bottom,
        fillcolor="rgba(255,176,32,.08)",
        line={"color": "rgba(255,176,32,.42)", "width": 1},
        layer="below",
    )
    stump_positions = np.linspace(left + (right - left) * 0.18, right - (right - left) * 0.18, 3)
    for stump_x in stump_positions:
        figure.add_shape(
            type="line",
            x0=float(stump_x),
            x1=float(stump_x),
            y0=wicket_top,
            y1=wicket_bottom,
            line={"color": "#D6A461", "width": 9},
        )
    figure.add_shape(
        type="line",
        x0=float(stump_positions[0] - (right - left) * 0.08),
        x1=float(stump_positions[-1] + (right - left) * 0.08),
        y0=wicket_top,
        y1=wicket_top,
        line={"color": "#E8BD78", "width": 8},
    )
    figure.add_shape(
        type="line",
        x0=max(0.0, stump_alignment - 0.22),
        x1=min(1.0, stump_alignment + 0.22),
        y0=min(0.98, wicket_bottom + 0.035),
        y1=min(0.98, wicket_bottom + 0.035),
        line={"color": "#F1F5F9", "width": 3},
    )
    figure.update_layout(
        title={"text": f"<b>{status_text}</b>", "x": 0.04, "xanchor": "left"},
        template="plotly_dark",
        paper_bgcolor="#07111F",
        plot_bgcolor="#07111F",
        height=500,
        margin={"l": 8, "r": 8, "t": 54, "b": 10},
        showlegend=False,
        xaxis={
            "range": [0, 1],
            "visible": False,
            "fixedrange": True,
            "showgrid": False,
            "zeroline": False,
        },
        yaxis={
            "range": [1, 0],
            "visible": False,
            "fixedrange": True,
            "showgrid": False,
            "zeroline": False,
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        annotations=[
            {
                "text": "Illustrative image-space wicket · not an official decision",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.02,
                "showarrow": False,
                "font": {"size": 11, "color": "#CBD5E1"},
            }
        ],
    )
    return figure


def _empty_figure(
    message: str,
    *,
    stump_alignment: float = 0.5,
    wicket_width: float = 0.08,
    wicket_top: float = 0.3,
    wicket_bottom: float = 0.8,
) -> go.Figure:
    figure = _front_view(
        stump_alignment,
        wicket_width,
        wicket_top,
        wicket_bottom,
        "INSUFFICIENT DATA",
    )
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 16, "color": "#F1F5F9"},
        bgcolor="rgba(7,17,31,.74)",
        borderpad=10,
    )
    return figure


def simulate_lbw(
    predicted_coordinates: Any | None,
    *,
    stump_alignment: float = 0.5,
    wicket_width: float = 0.08,
    wicket_top: float = 0.3,
    wicket_bottom: float = 0.8,
) -> tuple[dict[str, Any], go.Figure]:
    """Illustrate a predicted path relative to configurable wicket geometry.

    All coordinates and wicket dimensions are normalized image-space values.
    The result is a visualization aid, not a physical or official LBW ruling.
    """
    if not 0.0 <= stump_alignment <= 1.0:
        raise ValueError("stump_alignment must be between 0 and 1")
    if not 0.0 < wicket_width <= 1.0:
        raise ValueError("wicket_width must be greater than 0 and at most 1")
    if not 0.0 <= wicket_top < wicket_bottom <= 1.0:
        raise ValueError("wicket_top and wicket_bottom must define a range within [0, 1]")

    result: dict[str, Any] = {
        "status": "insufficient data",
        "intersection": None,
        "stump_alignment": float(stump_alignment),
        "wicket_width": float(wicket_width),
        "wicket_vertical_range": [float(wicket_top), float(wicket_bottom)],
        "disclaimer": DISCLAIMER,
    }
    if predicted_coordinates is None:
        return result, _empty_figure(
            "Select a delivery and generate a valid prediction window.",
            stump_alignment=stump_alignment,
            wicket_width=wicket_width,
            wicket_top=wicket_top,
            wicket_bottom=wicket_bottom,
        )

    coordinates = np.asarray(predicted_coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("predicted_coordinates must have shape (frames, 2)")
    valid = np.isfinite(coordinates).all(axis=1)
    if valid.sum() < 2:
        return result, _empty_figure(
            "At least two connected predicted positions are required.",
            stump_alignment=stump_alignment,
            wicket_width=wicket_width,
            wicket_top=wicket_top,
            wicket_bottom=wicket_bottom,
        )

    half_width = wicket_width / 2.0
    intersection: tuple[float, float] | None = None
    closest_lateral_distance = float("inf")
    valid_segments = 0
    for index in range(len(coordinates) - 1):
        if not valid[index] or not valid[index + 1]:
            continue
        valid_segments += 1
        first, second = coordinates[index], coordinates[index + 1]
        dx = float(second[0] - first[0])
        if abs(dx) < 1e-12:
            candidate_y = float((first[1] + second[1]) / 2.0)
            candidate_x = float(first[0])
        else:
            fraction = float(np.clip((stump_alignment - first[0]) / dx, 0.0, 1.0))
            candidate_x = float(first[0] + fraction * dx)
            candidate_y = float(first[1] + fraction * (second[1] - first[1]))
        lateral_distance = abs(candidate_x - stump_alignment)
        if lateral_distance <= half_width and lateral_distance < closest_lateral_distance:
            intersection = candidate_x, candidate_y
            closest_lateral_distance = lateral_distance
    if valid_segments == 0:
        return result, _empty_figure(
            "No connected predicted trajectory segments are available.",
            stump_alignment=stump_alignment,
            wicket_width=wicket_width,
            wicket_top=wicket_top,
            wicket_bottom=wicket_bottom,
        )

    simulated_hit = (
        intersection is not None
        and wicket_top <= intersection[1] <= wicket_bottom
    )
    result.update(
        {
            "status": "simulated hit" if simulated_hit else "simulated miss",
            "intersection": (
                {"x": intersection[0], "y": intersection[1]}
                if intersection is not None
                else None
            ),
        }
    )

    display_status = (
        "SIMULATED HITTING" if simulated_hit else "SIMULATED MISSING"
    )
    figure = _front_view(
        stump_alignment,
        wicket_width,
        wicket_top,
        wicket_bottom,
        display_status,
    )
    left = max(0.0, stump_alignment - half_width)
    right = min(1.0, stump_alignment + half_width)
    figure.add_trace(
        go.Scatter(
            x=[left, right, right, left, left],
            y=[wicket_top, wicket_top, wicket_bottom, wicket_bottom, wicket_top],
            mode="lines",
            fill="toself",
            fillcolor="rgba(255, 213, 79, 0.18)",
            name="Illustrative wicket area",
            line={"color": "#ffd54f", "width": 4},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[coordinate[0] if is_valid else None for coordinate, is_valid in zip(coordinates, valid)],
            y=[coordinate[1] if is_valid else None for coordinate, is_valid in zip(coordinates, valid)],
            mode="lines+markers",
            name="Predicted trajectory",
            line={"color": "#FF4D67", "width": 4, "dash": "dash"},
            marker={"size": 7},
            connectgaps=False,
        )
    )
    if intersection is not None:
        figure.add_trace(
            go.Scatter(
                x=[intersection[0]],
                y=[intersection[1]],
                mode="markers",
                name="Estimated path/wicket intersection",
                marker={
                    "color": "#FFB020",
                    "size": 15,
                    "symbol": "circle",
                },
            )
        )
    return result, figure
