"""Experimental, image-space LBW geometry visualization."""

from __future__ import annotations

from typing import Any

import numpy as np
import plotly.graph_objects as go

DISCLAIMER = (
    "Illustrative LBW simulation only. This is not an official decision, "
    "and the image-space wicket geometry is not calibrated."
)


def _empty_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.update_layout(
        title=message,
        template="plotly_dark",
        paper_bgcolor="#101f30",
        plot_bgcolor="#101f30",
        xaxis={"range": [0, 1], "title": "Normalized image X"},
        yaxis={"range": [1, 0], "title": "Normalized image Y"},
        annotations=[
            {
                "text": "Insufficient trajectory data",
                "xref": "paper",
                "yref": "paper",
                "x": 0.5,
                "y": 0.5,
                "showarrow": False,
            }
        ],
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
        return result, _empty_figure("Experimental LBW simulation — insufficient data")

    coordinates = np.asarray(predicted_coordinates, dtype=np.float64)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("predicted_coordinates must have shape (frames, 2)")
    valid = np.isfinite(coordinates).all(axis=1)
    if valid.sum() < 2:
        return result, _empty_figure("Experimental LBW simulation — insufficient data")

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
        return result, _empty_figure("Experimental LBW simulation — insufficient data")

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

    figure = go.Figure()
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
            line={"color": "#ef5350", "width": 4, "dash": "dash"},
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
                    "color": "#12c98a" if simulated_hit else "#ff7043",
                    "size": 13,
                    "symbol": "x",
                },
            )
        )
    figure.update_layout(
        title=(
            f"Experimental LBW simulation — {result['status']}<br>"
            "<sup>Illustrative image-space geometry; not an official decision</sup>"
        ),
        template="plotly_dark",
        paper_bgcolor="#101f30",
        plot_bgcolor="#101f30",
        xaxis={
            "range": [0, 1],
            "title": "Normalized image X",
            "showgrid": True,
            "gridcolor": "#304455",
        },
        yaxis={
            "range": [1, 0],
            "title": "Normalized image Y",
            "showgrid": True,
            "gridcolor": "#304455",
            "scaleanchor": "x",
            "scaleratio": 1,
        },
        annotations=[
            {
                "text": DISCLAIMER,
                "xref": "paper",
                "yref": "paper",
                "x": 0,
                "y": -0.22,
                "showarrow": False,
                "xanchor": "left",
                "font": {"size": 11, "color": "#b7c8d4"},
            }
        ],
        margin={"l": 50, "r": 20, "t": 75, "b": 70},
    )
    return result, figure
