"""CricVision AI Gradio dashboard."""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.prediction.predict import load_trained_model, predict_normalized_batch
from src.visualization.lbw import simulate_lbw
from src.visualization.media import MediaCache, MediaError, embedded_media_html
from src.visualization.simulation_3d import build_trajectory_3d_figure
from src.visualization.trajectory import (
    load_bounce_event,
    prepare_delivery_predictions,
    visualize_delivery,
)

MODEL_CHECKPOINTS = {
    "RNN": "rnn.pt",
    "LSTM": "lstm.pt",
    "Attention-LSTM": "attention_lstm_best.pt",
    "Transformer": "transformer_best.pt",
}

METRICS = ("MAE", "RMSE", "ADE", "FDE")
METRIC_ALIASES = {
    "MAE": {
        "mae",
        "maepx",
        "maepixels",
        "meanabsoluteerror",
        "meanabsoluteerrorpx",
        "meanabsoluteerrorpixels",
    },
    "RMSE": {
        "rmse",
        "rmsepx",
        "rmsepixels",
        "rootmeansquarederror",
        "rootmeansquarederrorpx",
        "rootmeansquarederrorpixels",
    },
    "ADE": {
        "ade",
        "adepx",
        "adepixels",
        "averagedisplacementerror",
        "averagedisplacementerrorpx",
        "averagedisplacementerrorpixels",
    },
    "FDE": {
        "fde",
        "fdepx",
        "fdepixels",
        "finaldisplacementerror",
        "finaldisplacementerrorpx",
        "finaldisplacementerrorpixels",
    },
}
EMPTY_METRICS = pd.DataFrame(columns=("model", *METRICS))
REVIEWED_DELIVERY_IDS = frozenset(range(1, 6))
REVIEWED_MODE = "Reviewed Delivery Mode (Default)"
EXPERIMENTAL_MODE = "Experimental Video Upload"
MIN_EXPERIMENTAL_COVERAGE = 0.5
MIN_VISIBLE_INPUT_FRAMES = 5
NORMALIZE_CSS = """
:root {
  color-scheme: dark;
  --cric-navy: #071321;
  --cric-panel: #101f30;
  --cric-panel-soft: #14283a;
  --cric-emerald: #12c98a;
  --cric-cyan: #33d6e8;
  --cric-text: #e8f1f7;
  --cric-muted: #9db1c2;
}
body, .gradio-container {
  background: var(--cric-navy) !important;
  color: var(--cric-text) !important;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif;
}
.gradio-container { max-width: 1500px !important; }
.tabs { border-color: #203849 !important; }
.tab-nav button {
  color: #a9bdcb !important;
  border-radius: 12px 12px 0 0 !important;
  font-weight: 650 !important;
}
.tab-nav button.selected {
  color: #12c98a !important;
  border-color: #12c98a !important;
  background: #102334 !important;
}
.block, .panel, .form {
  background: #0c1a29 !important;
  border-color: #203849 !important;
  border-radius: 16px !important;
}
.cric-header {
  background: radial-gradient(circle at 85% 20%, #123a49 0, transparent 38%),
              linear-gradient(125deg, #0b1c2e, #10293a);
  border: 1px solid #1c3c4c;
  border-radius: 22px;
  padding: 28px 34px;
  margin: 8px 0 20px;
}
.cric-header h1 { margin: 0; color: #f2fbff; font-size: clamp(2rem, 4vw, 3.2rem); }
.cric-header p { color: #a9c5d4; font-size: 1.08rem; margin: 8px 0 0; }
.metric-card, .content-card {
  background: var(--cric-panel) !important;
  border: 1px solid #203849 !important;
  border-radius: 18px !important;
  padding: 14px !important;
}
.metric-card { min-height: 112px; }
.metric-card label, .muted { color: var(--cric-muted) !important; }
.content-card {
  box-shadow: 0 12px 30px rgba(0, 0, 0, .18);
}
.content-card h2, .content-card h3 {
  color: #e8f1f7 !important;
  letter-spacing: .01em;
}
.prose a { color: #33d6e8 !important; }
input, textarea, select {
  background: #0b1a29 !important;
  border-color: #294356 !important;
}
button.primary {
  background: linear-gradient(90deg, #0eaa75, #12c98a) !important;
  border: 0 !important;
  color: #04150f !important;
  font-weight: 700 !important;
}
.pending-pill {
  display: inline-block; border: 1px solid #456071; border-radius: 999px;
  color: #b7c8d4; padding: 4px 10px; font-size: .82rem;
}
.media-note {
  color: #9db1c2;
  border-left: 3px solid #12c98a;
  padding: 8px 12px;
  background: #0c1a29;
}
.drs-card {
  background: #101f30; border: 1px solid #203849; border-radius: 16px;
  padding: 18px; min-height: 132px; margin: 8px 0;
}
@media (max-width: 760px) {
  .cric-header { padding: 22px; }
  .gradio-container { padding: 8px !important; }
}
"""


def _normalize_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def resolve_project_root(project_root: str | Path | None = None) -> Path:
    """Resolve the configured workspace without requiring Colab-specific paths."""
    configured = project_root or os.environ.get("CRICVISION_PROJECT_DIR")
    return Path(configured).expanduser().resolve() if configured else Path(__file__).resolve().parent


def discover_deliveries(project_root: str | Path) -> dict[int, dict[str, Path]]:
    """Find delivery folders that contain trajectory CSVs."""
    outputs = Path(project_root) / "outputs"
    deliveries: dict[int, dict[str, Path]] = {}
    if not outputs.is_dir():
        return deliveries
    for trajectory_path in outputs.glob("delivery_*/trajectory.csv"):
        match = re.fullmatch(r"delivery_(\d+)", trajectory_path.parent.name)
        if match is None:
            continue
        delivery_id = int(match.group(1))
        deliveries[delivery_id] = {
            "directory": trajectory_path.parent,
            "trajectory": trajectory_path,
            "metadata": trajectory_path.parent / "metadata.json",
            "bounce": trajectory_path.parent / "bounce_results.json",
            "video": Path(project_root) / "data" / "raw_videos" / f"delivery_{delivery_id:02d}.mp4",
        }
    return dict(sorted(deliveries.items()))


def discover_models(project_root: str | Path) -> dict[str, Path]:
    """Return only model checkpoints that are actually present."""
    model_dir = Path(project_root) / "outputs" / "trained_models"
    return {
        model_name: model_dir / filename
        for model_name, filename in MODEL_CHECKPOINTS.items()
        if (model_dir / filename).is_file()
    }


def _metric_column_map(columns: list[Any]) -> dict[str, Any]:
    aliases = {
        "model": {"model", "modelname", "modeltype", "architecture", "algorithm"},
        **METRIC_ALIASES,
    }
    normalized = {_normalize_key(column): column for column in columns}
    result: dict[str, Any] = {}
    for canonical, names in aliases.items():
        for name in names:
            if name in normalized:
                result[canonical] = normalized[name]
                break
    return result


def standardize_metrics(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize common wide and long-form metrics CSV schemas for charting."""
    if data.empty:
        return EMPTY_METRICS.copy()
    columns = _metric_column_map(list(data.columns))
    if "model" not in columns:
        return EMPTY_METRICS.copy()

    metric_column = next(
        (
            column
            for column in data.columns
            if _normalize_key(column) in {"metric", "metricname", "metrictype"}
        ),
        None,
    )
    value_column = next(
        (
            column
            for column in data.columns
            if _normalize_key(column)
            in {
                "value",
                "valuepx",
                "valuepixels",
                "score",
                "scorepx",
                "metricvalue",
            }
        ),
        None,
    )
    if metric_column is not None and value_column is not None:
        metric_names = {
            _normalize_key(name): canonical
            for canonical, names in METRIC_ALIASES.items()
            for name in names
        }
        long_data = pd.DataFrame(
            {
                "model": data[columns["model"]].astype(str),
                "metric": data[metric_column].map(
                    lambda value: metric_names.get(_normalize_key(value))
                ),
                "value": pd.to_numeric(data[value_column], errors="coerce"),
            }
        ).dropna(subset=["metric", "value"])
        if long_data.empty:
            return EMPTY_METRICS.copy()
        wide_data = long_data.pivot_table(
            index="model",
            columns="metric",
            values="value",
            aggfunc="mean",
        ).reset_index()
        wide_data.columns.name = None
        for metric in METRICS:
            if metric not in wide_data:
                wide_data[metric] = np.nan
        return wide_data[["model", *METRICS]]

    result = pd.DataFrame({"model": data[columns["model"]].astype(str)})
    for metric in METRICS:
        source_column = columns.get(metric)
        result[metric] = (
            pd.to_numeric(data[source_column], errors="coerce")
            if source_column is not None
            else np.nan
        )
    return result


def _read_metric_source(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    if not path.is_file():
        return pd.DataFrame(), EMPTY_METRICS.copy(), f"{path.name} not found."
    try:
        raw = pd.read_csv(path)
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as error:
        return pd.DataFrame(), EMPTY_METRICS.copy(), f"Could not read {path.name}: {error}"
    standardized = standardize_metrics(raw)
    if standardized.empty:
        return raw, standardized, f"{path.name} has no recognized model/metric columns."
    return raw, standardized, ""


def _project_snapshot(project_root: Path) -> dict[str, Any]:
    deliveries = discover_deliveries(project_root)
    total_frames = 0
    for record in deliveries.values():
        try:
            if record["metadata"].is_file():
                with record["metadata"].open(encoding="utf-8") as file:
                    metadata = json.load(file)
                recorded_frames = metadata.get("total_frames")
                total_frames += (
                    int(recorded_frames)
                    if recorded_frames is not None
                    else len(pd.read_csv(record["trajectory"]))
                )
            else:
                total_frames += len(pd.read_csv(record["trajectory"]))
        except (OSError, ValueError, TypeError, pd.errors.ParserError):
            try:
                total_frames += len(pd.read_csv(record["trajectory"]))
            except (OSError, pd.errors.ParserError):
                continue

    graph_dir = project_root / "outputs" / "graphs"
    real_eval_raw, real_eval, real_eval_status = _read_metric_source(
        graph_dir / "real_evaluation_results.csv"
    )
    real_comparison_raw, real_comparison, real_comparison_status = _read_metric_source(
        graph_dir / "real_model_comparison.csv"
    )
    synthetic_raw, synthetic, synthetic_status = _read_metric_source(
        graph_dir / "step8_synthetic_test_metrics.csv"
    )
    models = discover_models(project_root)
    loss_images = sorted(
        path
        for folder in (graph_dir, project_root / "outputs" / "trained_models")
        if folder.is_dir()
        for path in folder.glob("*.png")
        if "loss" in path.stem.lower() or "training" in path.stem.lower()
    )
    return {
        "deliveries": deliveries,
        "total_frames": total_frames,
        "models": models,
        "real_eval_raw": real_eval_raw,
        "real_eval": real_eval,
        "real_eval_status": real_eval_status,
        "real_comparison_raw": real_comparison_raw,
        "real_comparison": real_comparison,
        "real_comparison_status": real_comparison_status,
        "synthetic_raw": synthetic_raw,
        "synthetic": synthetic,
        "synthetic_status": synthetic_status,
        "loss_images": loss_images,
    }


def _best_model(metrics: pd.DataFrame) -> tuple[str, str]:
    if metrics.empty or "ADE" not in metrics:
        return "Unavailable", "No ADE results found"
    valid = metrics[["model", "ADE"]].dropna(subset=["ADE"])
    if valid.empty:
        return "Unavailable", "No ADE results found"
    grouped = valid.groupby("model", as_index=False)["ADE"].mean()
    best = grouped.loc[grouped["ADE"].idxmin()]
    return str(best["model"]), f"ADE {best['ADE']:.2f} px"


def _max_delivery_frame(deliveries: dict[int, dict[str, Path]]) -> int:
    maximum = 0
    for record in deliveries.values():
        try:
            frames = pd.read_csv(record["trajectory"])["frame"]
            maximum = max(maximum, int(frames.max()))
        except (OSError, KeyError, TypeError, ValueError, pd.errors.ParserError):
            continue
    return max(maximum, 1)


def _preferred_delivery_frame(delivery: dict[str, Path]) -> tuple[int, int]:
    """Return a delivery's slider bound and a complete-horizon default origin."""
    try:
        frames = pd.to_numeric(
            pd.read_csv(delivery["trajectory"])["frame"],
            errors="coerce",
        ).dropna()
        maximum = max(0, int(frames.max())) if not frames.empty else 0
    except (OSError, KeyError, TypeError, ValueError, pd.errors.ParserError):
        maximum = 0
    preferred = min(maximum, max(9, maximum - 5)) if maximum >= 9 else 0
    return maximum, preferred


def _empty_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"size": 16, "color": "#9db1c2"},
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101f30",
        plot_bgcolor="#101f30",
        height=420,
        margin={"l": 35, "r": 25, "t": 45, "b": 45},
    )
    return figure


def _metric_figure(metrics: pd.DataFrame, metric: str, title: str) -> go.Figure:
    if metric not in METRICS or metrics.empty or metric not in metrics:
        return _empty_figure(f"{title}: results are not available yet")
    values = metrics[["model", metric]].dropna(subset=[metric])
    if values.empty:
        return _empty_figure(f"{title}: {metric} values are not available")
    values = values.groupby("model", as_index=False)[metric].mean()
    figure = px.bar(
        values,
        x="model",
        y=metric,
        color="model",
        title=f"{title} — {metric} (pixels)",
        template="plotly_dark",
        color_discrete_sequence=["#12c98a", "#33d6e8", "#668cff", "#e7bb55", "#b57cff"],
    )
    figure.update_layout(
        showlegend=False,
        paper_bgcolor="#101f30",
        plot_bgcolor="#101f30",
        xaxis_title="Model",
        yaxis_title=f"{metric} (pixels)",
        margin={"l": 45, "r": 25, "t": 60, "b": 60},
    )
    return figure


def _loss_figure(project_root: Path) -> go.Figure:
    folders = (
        project_root / "outputs" / "trained_models",
        project_root / "outputs" / "graphs",
    )
    history_paths = sorted(
        {
            path
            for folder in folders
            if folder.is_dir()
            for pattern in ("*.history.json", "*history*.json")
            for path in folder.glob(pattern)
        }
    )
    figure = go.Figure()
    load_issues: list[str] = []
    for path in history_paths:
        try:
            with path.open(encoding="utf-8") as file:
                history = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            load_issues.append(f"{path.name}: {error}")
            continue
        for key, label in (("train_loss", "Training"), ("validation_loss", "Validation")):
            values = history.get(key, [])
            if isinstance(values, list) and values:
                figure.add_trace(
                    go.Scatter(
                        x=list(range(1, len(values) + 1)),
                        y=values,
                        mode="lines+markers",
                        name=f"{path.name}: {label}",
                    )
                )
    if not figure.data:
        message = "No saved training loss histories were found"
        if load_issues:
            message += "; could not read " + ", ".join(load_issues)
        return _empty_figure(message)
    figure.update_layout(
        title=(
            "Saved training and validation loss"
            if not load_issues
            else "Saved loss histories (some files could not be read)"
        ),
        xaxis_title="Epoch",
        yaxis_title="Masked MSE loss",
        template="plotly_dark",
        paper_bgcolor="#101f30",
        plot_bgcolor="#101f30",
        margin={"l": 45, "r": 25, "t": 60, "b": 45},
    )
    return figure


@lru_cache(maxsize=4)
def _load_model_once(checkpoint_path: str):
    """Load each checkpoint once per process for CPU-only inference."""
    return load_trained_model(checkpoint_path, device="cpu")


def _find_process_video() -> Callable[..., Any] | None:
    for module_name in (
        "src.computer_vision",
        "src.computer_vision.pipeline",
        "src.computer_vision.process_video",
        "src.computer_vision.video_pipeline",
        "src.computer_vision.detection",
        "src.computer_vision.tracking",
    ):
        try:
            module = importlib.import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name == module_name:
                continue
            raise
        processor = getattr(module, "process_video", None)
        if callable(processor):
            return processor
    return None


def _run_video_processor(
    processor: Callable[..., Any],
    video_path: str | Path,
    output_dir: str | Path,
    *,
    delivery_id: int,
    tracking_config: dict[str, Any] | None = None,
) -> Any:
    """Run the CV API with its documented per-upload tracking settings file."""
    output_dir = Path(output_dir)
    if tracking_config is not None:
        settings_path = output_dir / "tracking.json"
        with settings_path.open("x", encoding="utf-8") as settings_file:
            json.dump(tracking_config, settings_file, indent=2)
    return processor(
        str(video_path),
        str(output_dir),
        delivery_id=delivery_id,
    )


def _validate_tracking_config(raw_config: str | None) -> dict[str, Any]:
    """Validate semi-automatic settings against Bilal's tracking.json contract."""
    if not raw_config or not raw_config.strip():
        raise ValueError("Enter tracking.json settings with two consecutive anchors.")
    try:
        config = json.loads(raw_config)
    except json.JSONDecodeError as error:
        raise ValueError(f"Tracking settings are not valid JSON: {error}") from error
    if not isinstance(config, dict):
        raise ValueError("Tracking settings must be a JSON object.")
    unknown = set(config).difference({"color", "anchors", "bounce_frame"})
    if unknown:
        raise ValueError(f"Unsupported tracking settings: {sorted(unknown)}")
    color = config.get("color", "auto")
    if color not in {"auto", "red", "yellow"}:
        raise ValueError("Tracking color must be auto, red, or yellow.")
    raw_anchors = config.get("anchors")
    if not isinstance(raw_anchors, dict) or not raw_anchors:
        raise ValueError("Semi-automatic tracking requires an anchors object.")
    anchors: dict[str, list[float] | None] = {}
    for raw_frame, raw_point in raw_anchors.items():
        try:
            frame = int(raw_frame)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid anchor frame: {raw_frame!r}") from error
        if frame < 0:
            raise ValueError("Anchor frame numbers must be non-negative.")
        if raw_point is None:
            anchors[str(frame)] = None
            continue
        if (
            not isinstance(raw_point, (list, tuple))
            or len(raw_point) != 2
            or any(isinstance(value, bool) for value in raw_point)
        ):
            raise ValueError(f"Anchor {frame} must be [x, y] or null.")
        point = np.asarray(raw_point, dtype=np.float64)
        if not np.isfinite(point).all() or (point < 0).any():
            raise ValueError(f"Anchor {frame} coordinates must be finite and non-negative.")
        anchors[str(frame)] = [float(point[0]), float(point[1])]
    anchor_frames = {int(frame) for frame, point in anchors.items() if point is not None}
    if not any(frame + 1 in anchor_frames for frame in anchor_frames):
        raise ValueError("Provide ball positions on two consecutive clear frames.")
    result: dict[str, Any] = {"color": color, "anchors": anchors}
    if "bounce_frame" in config:
        bounce_frame = config["bounce_frame"]
        if bounce_frame is not None and (
            isinstance(bounce_frame, bool)
            or not isinstance(bounce_frame, int)
            or bounce_frame < 0
        ):
            raise ValueError("bounce_frame must be a non-negative integer or null.")
        result["bounce_frame"] = bounce_frame
    return result


def _tracking_quality(
    trajectory_path: Path,
    metadata_path: Path | None,
) -> dict[str, Any]:
    """Calculate upload coverage and frame lists from the returned trajectory CSV."""
    try:
        data = pd.read_csv(trajectory_path)
    except (OSError, UnicodeError, pd.errors.ParserError, ValueError) as error:
        raise ValueError(f"Could not read tracking CSV: {error}") from error
    if data.empty or not {"frame", "visible"}.issubset(data.columns):
        raise ValueError("Tracking CSV must contain frame and visible columns.")
    frames = pd.to_numeric(data["frame"], errors="coerce")
    visibility = pd.to_numeric(data["visible"], errors="coerce")
    if (
        frames.isna().any()
        or not np.isfinite(frames).all()
        or (frames < 0).any()
        or not np.equal(frames, np.floor(frames)).all()
        or visibility.isna().any()
        or not visibility.isin((0, 1)).all()
    ):
        raise ValueError("Tracking CSV has invalid frame numbers or visibility flags.")
    data = pd.DataFrame(
        {"frame": frames.astype(int), "visible": visibility.astype(int)}
    )
    if data["frame"].duplicated().any():
        raise ValueError("Tracking CSV has duplicate frame numbers.")

    metadata: dict[str, Any] = {}
    warnings_list: list[str] = []
    if metadata_path is not None and metadata_path.is_file():
        metadata, metadata_error = _read_result_json(metadata_path)
        if metadata_error:
            warnings_list.append(metadata_error)
            metadata = {}
    else:
        warnings_list.append("Metadata JSON is unavailable; frame counts come from the CSV.")
    frame_total_value = metadata.get("total_frames")
    try:
        total_frames = (
            int(frame_total_value)
            if frame_total_value is not None
            else int(data["frame"].max()) + 1
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Metadata total_frames must be a positive integer.") from error
    if total_frames < 1 or (data["frame"] >= total_frames).any():
        raise ValueError("Tracking CSV frame numbers do not match metadata total_frames.")

    visibility_by_frame = {
        int(row.frame): bool(row.visible)
        for row in data.itertuples(index=False)
    }
    detected_frames = [
        frame
        for frame in range(total_frames)
        if visibility_by_frame.get(frame, False)
    ]
    missing_frames = [
        frame
        for frame in range(total_frames)
        if not visibility_by_frame.get(frame, False)
    ]
    reported_visible = metadata.get("visible_frames")
    if reported_visible is not None:
        try:
            if int(reported_visible) != len(detected_frames):
                warnings_list.append(
                    "metadata visible_frames disagrees with the trajectory CSV."
                )
        except (TypeError, ValueError):
            warnings_list.append("metadata visible_frames is not a valid integer.")
    metadata_warnings = metadata.get("warnings", [])
    if isinstance(metadata_warnings, str):
        metadata_warnings = [metadata_warnings]
    if isinstance(metadata_warnings, list):
        warnings_list.extend(str(value) for value in metadata_warnings)
    return {
        "total_frames": total_frames,
        "detected_frames": detected_frames,
        "missing_frames": missing_frames,
        "visible_count": len(detected_frames),
        "coverage": len(detected_frames) / total_frames,
        "tracking_method": metadata.get("tracking_method", "Unavailable"),
        "observation_source": metadata.get("observation_source", "Unavailable"),
        "warnings": warnings_list,
        "visibility_by_frame": visibility_by_frame,
    }


def _eligible_upload_origin(quality: dict[str, Any]) -> int | None:
    """Select a complete forecast origin with at least half the input frames visible."""
    visible = quality["visibility_by_frame"]
    total_frames = quality["total_frames"]
    candidates: list[tuple[int, int]] = []
    for origin in range(9, total_frames - 5):
        input_frames = range(origin - 9, origin + 1)
        future_frames = range(origin + 1, origin + 6)
        if any(frame not in visible for frame in (*input_frames, *future_frames)):
            continue
        visible_inputs = sum(visible[frame] for frame in input_frames)
        if visible_inputs < MIN_VISIBLE_INPUT_FRAMES:
            continue
        if not any(visible[frame] for frame in future_frames):
            continue
        candidates.append((visible_inputs, origin))
    return max(candidates)[1] if candidates else None


def _bounce_results_with_coordinates(
    value: Any,
    output_dir: Path,
    delivery_id: int,
) -> Any:
    """Ignore empty estimated-bounce sidecars while retaining visible estimates."""
    bounce_results = _resolve_result_path(value, output_dir)
    if bounce_results is None and isinstance(value, dict):
        bounce_results = value
    if bounce_results is None:
        return None
    point, _ = load_bounce_event(
        bounce_results,
        delivery_id,
        require_point=False,
    )
    return bounce_results if point is not None else None


def _format_tracking_quality(quality: dict[str, Any], output_dir: Path) -> str:
    detected = ", ".join(map(str, quality["detected_frames"])) or "none"
    missing = ", ".join(map(str, quality["missing_frames"])) or "none"
    warnings_text = (
        "\n".join(f"- {warning}" for warning in quality["warnings"])
        if quality["warnings"]
        else "None"
    )
    return (
        f"**Tracking method:** {quality['tracking_method']}  \n"
        f"**Observation source:** {quality['observation_source']}  \n"
        f"**Detected frames ({quality['visible_count']}):** {detected}  \n"
        f"**Missing frames ({len(quality['missing_frames'])}):** {missing}  \n"
        f"**Pipeline warnings:**  \n{warnings_text}  \n"
        f"**Experimental output folder:** `{output_dir}`"
    )


def _process_experimental_upload(
    project_root: Path,
    upload_path: str | Path,
    processor: Callable[..., Any],
    models: dict[str, Path],
    model_name: str,
    slow_motion_factor: float,
    tracking_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one isolated upload, report track quality, and gate weak predictions."""
    upload = Path(upload_path)
    if not upload.is_file():
        raise FileNotFoundError(f"Uploaded file not found: {upload}")
    if model_name != "Baseline" and model_name not in models:
        raise FileNotFoundError("No selected trained checkpoint is available.")

    output_dir = (
        project_root
        / "outputs"
        / "experimental_uploads"
        / uuid.uuid4().hex
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    source_video = output_dir / f"input{upload.suffix.lower() or '.mp4'}"
    shutil.copy2(upload, source_video)
    processing_result = _run_video_processor(
        processor,
        source_video,
        output_dir,
        delivery_id=1,
        tracking_config=tracking_config,
    )
    if not isinstance(processing_result, dict):
        raise ValueError("process_video() must return a dictionary of output paths.")

    trajectory_path = _resolve_result_path(
        processing_result.get("trajectory_csv"),
        output_dir,
    )
    metadata_path = _resolve_result_path(
        processing_result.get("metadata_json"),
        output_dir,
    )
    cv_preview = _resolve_result_path(
        processing_result.get("annotated_video"),
        output_dir,
    )
    result: dict[str, Any] = {
        "status": "Experimental video processing completed.",
        "source_video": str(source_video),
        "annotated_video": str(cv_preview) if cv_preview else None,
        "download_file": str(cv_preview) if cv_preview else None,
        "bounce_message": "**Estimated bounce:** unavailable.",
        "prediction_message": "**Prediction suppressed:** trajectory CSV was not returned.",
        "coverage": None,
        "tracking_details": (
            f"Tracking coverage unavailable because no trajectory CSV was returned.  \n"
            f"**Experimental output folder:** `{output_dir}`"
        ),
    }
    if trajectory_path is None:
        return result

    quality = _tracking_quality(trajectory_path, metadata_path)
    result["coverage"] = quality["coverage"] * 100.0
    result["tracking_details"] = _format_tracking_quality(quality, output_dir)
    if quality["coverage"] < MIN_EXPERIMENTAL_COVERAGE:
        result.update(
            status=(
                f"**Insufficient tracking:** coverage is {quality['coverage']:.2%}; "
                "at least 50% is required. Prediction was not run."
            ),
            prediction_message=(
                "**Prediction suppressed:** experimental tracking is below the "
                "minimum coverage threshold."
            ),
        )
        return result

    origin_frame = _eligible_upload_origin(quality)
    if origin_frame is None:
        result.update(
            status=(
                "Tracking coverage passed the global threshold, but no complete "
                "10-input/5-output window has at least five visible inputs and a "
                "visible comparison target."
            ),
            prediction_message=(
                "**Prediction suppressed:** no eligible input window is available."
            ),
        )
        return result

    predictor = (
        "baseline"
        if model_name == "Baseline"
        else _load_model_once(str(models[model_name].resolve()))
    )
    predictors: dict[str, Any] = {model_name: predictor}
    if model_name != "Baseline":
        predictors["Baseline"] = "baseline"
    bounce_results = _bounce_results_with_coordinates(
        processing_result.get("bounce_results"),
        output_dir,
        delivery_id=1,
    )
    artifacts = visualize_delivery(
        video_path=source_video,
        trajectory=trajectory_path,
        predictors=predictors,
        output_dir=output_dir / "prediction_visualizations",
        delivery_id=1,
        model_name=model_name,
        origin_frame=origin_frame,
        bounce_results=bounce_results,
        slow_motion_factor=float(slow_motion_factor),
    )
    forecast = artifacts["prediction_records"][artifacts["origin_frame"]][model_name]
    point = artifacts.get("bounce_point")
    if point is not None and artifacts.get("bounce_frame") is not None:
        bounce_message = (
            f"**Estimated bounce:** ({point[0]:.1f}, {point[1]:.1f}) px at frame "
            f"{artifacts['bounce_frame']}."
        )
    elif point is not None:
        bounce_message = (
            f"**Estimated bounce:** ({point[0]:.1f}, {point[1]:.1f}) px; event "
            "frame unavailable, so its marker is suppressed."
        )
    else:
        bounce_message = "**Estimated bounce:** unavailable."
    prediction_message = (
        f"**Prediction ADE:** {forecast['prediction_error_px']:.2f} px."
        if forecast["prediction_error_px"] is not None
        else "**Prediction ADE:** unavailable (no visible future targets)."
    )
    result.update(
        status=(
            f"Experimental prediction complete — {model_name}, origin frame "
            f"{artifacts['origin_frame']}. Reviewed deliveries were not modified."
        ),
        annotated_video=str(artifacts["annotated_video"]),
        download_file=str(artifacts["annotated_video"]),
        bounce_message=bounce_message,
        prediction_message=prediction_message,
    )
    return result


def _resolve_result_path(value: Any, output_dir: Path) -> Path | None:
    if value is None or not isinstance(value, (str, os.PathLike)):
        return None
    requested = Path(value)
    candidates = (
        (requested,)
        if requested.is_absolute()
        else (output_dir / requested, requested)
    )
    return next((path for path in candidates if path.is_file()), None)


def _video_for_delivery(project_root: Path, delivery_id: int) -> Path:
    candidates = (
        project_root / "data" / "raw_videos" / f"delivery_{delivery_id:02d}.mp4",
        project_root / "data" / "raw" / f"delivery_{delivery_id:02d}.mp4",
    )
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


def _load_video_dimensions(
    metadata_path: Path,
    video_path: Path | None = None,
) -> tuple[int, int]:
    if metadata_path.is_file():
        with metadata_path.open(encoding="utf-8") as file:
            metadata = json.load(file)
        if "width" in metadata and "height" in metadata:
            width, height = int(metadata["width"]), int(metadata["height"])
            if width >= 2 and height >= 2:
                return width, height
            raise ValueError(f"invalid dimensions in {metadata_path}")
    if video_path is None or not video_path.is_file():
        raise FileNotFoundError(f"video metadata not found: {metadata_path}")
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"could not open video: {video_path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if width < 2 or height < 2:
        raise ValueError(f"invalid video dimensions: {video_path}")
    return width, height


def _delivery_id_from_choice(choice: str | None) -> int | None:
    if not choice:
        return None
    match = re.fullmatch(r"delivery_(\d+)", str(choice))
    return int(match.group(1)) if match else None


def _plot_trajectory_analytics(
    forecast: dict[str, Any],
    bounce_point: tuple[float, float] | None,
    bounce_frame: int | None,
) -> tuple[go.Figure, go.Figure, go.Figure]:
    input_frames = np.asarray(forecast["input_frames"])
    input_mask = np.asarray(forecast["input_mask"], dtype=bool)
    observed = np.asarray(forecast["input_coordinates"])
    future_frames = np.asarray(forecast["actual_frames"])
    actual_mask = np.asarray(forecast["actual_mask"], dtype=bool)
    actual = np.asarray(forecast["actual_coordinates"])
    predicted = np.asarray(forecast["predicted_coordinates"])
    origin = int(forecast["origin_frame"])

    xy = go.Figure()
    if input_mask.any():
        xy.add_trace(
            go.Scatter(
                x=observed[input_mask, 0],
                y=observed[input_mask, 1],
                mode="lines+markers",
                name="Observed",
                line={"color": "#12c98a", "width": 3},
            )
        )
    if actual_mask.any():
        xy.add_trace(
            go.Scatter(
                x=actual[actual_mask, 0],
                y=actual[actual_mask, 1],
                mode="lines+markers",
                name="Actual future",
                line={"color": "#33d6e8", "width": 3},
            )
        )
    xy.add_trace(
        go.Scatter(
            x=predicted[:, 0],
            y=predicted[:, 1],
            mode="lines+markers",
            name="Predicted future",
            line={"color": "#ff5b66", "width": 3, "dash": "dash"},
        )
    )
    if bounce_point is not None and bounce_frame is not None and origin >= bounce_frame:
        xy.add_trace(
            go.Scatter(
                x=[bounce_point[0]],
                y=[bounce_point[1]],
                mode="markers",
                name="Estimated bounce",
                marker={"color": "#ffe36e", "size": 13, "symbol": "x"},
            )
        )
    xy.update_layout(
        title=f"Trajectory at origin frame {origin}",
        xaxis_title="X (pixels)",
        yaxis_title="Y (pixels)",
        yaxis={"autorange": "reversed"},
        template="plotly_dark",
        paper_bgcolor="#101f30",
        plot_bgcolor="#101f30",
    )

    x_chart = go.Figure()
    y_chart = go.Figure()
    for chart, coordinate_index, axis_name in (
        (x_chart, 0, "X"),
        (y_chart, 1, "Y"),
    ):
        if input_mask.any():
            chart.add_trace(
                go.Scatter(
                    x=input_frames[input_mask],
                    y=observed[input_mask, coordinate_index],
                    mode="lines+markers",
                    name="Observed",
                    line={"color": "#12c98a", "width": 2},
                )
            )
        if actual_mask.any():
            chart.add_trace(
                go.Scatter(
                    x=future_frames[actual_mask],
                    y=actual[actual_mask, coordinate_index],
                    mode="lines+markers",
                    name="Actual future",
                    line={"color": "#33d6e8", "width": 2},
                )
            )
        chart.add_trace(
            go.Scatter(
                x=future_frames,
                y=predicted[:, coordinate_index],
                mode="lines+markers",
                name="Predicted future",
                line={"color": "#ff5b66", "width": 2, "dash": "dash"},
            )
        )
        chart.update_layout(
            title=f"{axis_name} coordinate by frame",
            xaxis_title="Frame",
            yaxis_title=f"{axis_name} (pixels)",
            template="plotly_dark",
            paper_bgcolor="#101f30",
            plot_bgcolor="#101f30",
        )
    return xy, x_chart, y_chart


def _selected_forecast(
    project_root: Path,
    deliveries: dict[int, dict[str, Path]],
    models: dict[str, Path],
    delivery_id: int,
    model_name: str,
    requested_frame: float,
) -> dict[str, Any]:
    """Load one visibility-aware prediction window for interactive views."""
    if delivery_id not in deliveries:
        raise FileNotFoundError("No processed delivery is selected.")
    if model_name != "Baseline" and model_name not in models:
        raise FileNotFoundError("No selected trained model is available.")
    record = deliveries[delivery_id]
    width, height = _load_video_dimensions(
        record["metadata"],
        _video_for_delivery(project_root, delivery_id),
    )
    model = (
        "baseline"
        if model_name == "Baseline"
        else _load_model_once(str(models[model_name].resolve()))
    )
    forecasts = prepare_delivery_predictions(
        record["trajectory"],
        {model_name: model, "Baseline": "baseline"},
        width=width,
        height=height,
        delivery_id=delivery_id,
    )
    if not forecasts:
        raise ValueError("No complete ten-frame input windows found.")
    origin = min(
        forecasts,
        key=lambda candidate: abs(candidate - int(requested_frame)),
    )
    forecast = forecasts[origin][model_name]
    bounce_path = record["bounce"] if record["bounce"].is_file() else None
    bounce_point, bounce_frame = load_bounce_event(bounce_path, delivery_id)
    return {
        "delivery_id": delivery_id,
        "model_name": model_name,
        "origin": origin,
        "forecast": forecast,
        "model": model,
        "bounce_point": bounce_point,
        "bounce_frame": bounce_frame,
        "width": width,
        "height": height,
    }


def _read_result_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"{path.name} not found."
    try:
        with path.open(encoding="utf-8") as file:
            result = json.load(file)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        return None, f"Could not read {path.name}: {error}"
    if not isinstance(result, dict):
        return None, f"{path.name} must contain a JSON object."
    return result, None


def _time_range(value: Any) -> tuple[float, float] | None:
    if isinstance(value, dict):
        start = next(
            (value[key] for key in ("start_sec", "start", "min", "from") if key in value),
            None,
        )
        end = next(
            (value[key] for key in ("end_sec", "end", "max", "to") if key in value),
            None,
        )
        if start is not None and end is not None:
            try:
                first, second = float(start), float(end)
            except (TypeError, ValueError):
                return None
            if not np.isfinite([first, second]).all():
                return None
            return (min(first, second), max(first, second))
        value = value.get("time_sec", value.get("timestamp_sec"))
    if isinstance(value, (list, tuple)):
        if len(value) == 1:
            value = value[0]
        elif len(value) >= 2:
            try:
                first, second = float(value[0]), float(value[1])
            except (TypeError, ValueError):
                return None
            if not np.isfinite([first, second]).all():
                return None
            return (min(first, second), max(first, second))
    try:
        scalar = float(value)
    except (TypeError, ValueError):
        if isinstance(value, str):
            numbers = re.findall(r"(?<![\d.])-?\d+(?:\.\d+)?", value)
            if len(numbers) >= 2:
                first, second = float(numbers[0]), float(numbers[1])
                if not np.isfinite([first, second]).all():
                    return None
                return (min(first, second), max(first, second))
        return None
    return (scalar, scalar) if np.isfinite(scalar) else None


def _display_boolean(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "1"}:
            return True
        if normalized in {"false", "no", "0"}:
            return False
    return None


def _stage_image_for_display(
    media: MediaCache,
    source: Path | None,
    label: str,
    status_parts: list[str],
):
    if source is None or not source.is_file():
        return None
    try:
        return media.image(source)
    except (OSError, MediaError, ValueError) as error:
        status_parts.append(f"{label} could not be decoded: {error}")
        return None


def _video_fallback_html(
    original_video: str | Path | None,
    annotated_video: str | Path | None,
) -> str:
    fallback_parts = []
    for label, path in (
        ("Original video", original_video),
        ("Annotated video", annotated_video),
    ):
        if path is not None:
            fallback_parts.append(
                f"<section><h3>{label}</h3>"
                f"{embedded_media_html(path, 'video')}</section>"
            )
    if not fallback_parts:
        return '<p class="media-note">Embedded video fallback is unavailable.</p>'
    return (
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));'
        'gap:16px;background:#071321;padding:12px;border-radius:14px">'
        + "".join(fallback_parts)
        + "</div>"
    )


def _ultraedge_view(
    project_root: Path,
    media: MediaCache | None = None,
) -> tuple[Any, Any, Any, Any, str, str]:
    media = media or MediaCache(project_root)
    folder = project_root / "outputs" / "ultraedge"
    audio = folder / "original_audio.wav"
    waveform = folder / "audio_waveform.png"
    spikes = folder / "spike_detection.png"
    result, json_error = _read_result_json(folder / "edge_results.json")
    available = [
        path.name
        for path in (audio, waveform, spikes)
        if path.is_file()
    ]
    status_parts = [f"Available assets: {', '.join(available)}" if available else "No UltraEdge assets found."]
    if json_error:
        status_parts.append(json_error)
    else:
        status_parts.append("Loaded edge_results.json.")
    staged_audio = None
    if audio.is_file():
        try:
            staged_audio = media.audio(audio)
        except (OSError, MediaError) as error:
            status_parts.append(f"Audio could not be decoded for playback: {error}")
    staged_waveform = _stage_image_for_display(
        media,
        waveform if waveform.is_file() else None,
        "audio_waveform.png",
        status_parts,
    )
    staged_spikes = _stage_image_for_display(
        media,
        spikes if spikes.is_file() else None,
        "spike_detection.png",
        status_parts,
    )

    timing_message = "Audio-visual timing difference unavailable."
    if result is not None:
        spike_detected = _display_boolean(result.get("audio_spike_detected"))
        raw_spike_time = result.get("audio_spike_time_sec")
        try:
            spike_time = float(raw_spike_time)
        except (TypeError, ValueError):
            spike_time = None
        if spike_time is not None and not np.isfinite(spike_time):
            spike_time = None
        visual_range = _time_range(result.get("visual_contact_time_range"))
        verified = _display_boolean(result.get("synchronization_verified"))
        if spike_detected is False:
            timing_message = "No audio spike is marked as detected; timing difference unavailable."
        elif spike_time is not None and visual_range is not None:
            start, end = visual_range
            delta = max(start - spike_time, 0.0, spike_time - end)
            relation = (
                "audio spike falls within the visual interval"
                if delta == 0
                else "absolute offset from the nearest visual-interval edge"
            )
            timing_message = (
                f"**Audio–visual timing difference:** {delta:.3f} sec "
                f"({relation})."
            )
        else:
            timing_message = "Audio-visual timing difference unavailable: spike time or visual interval is missing."
        verification_text = (
            "Synchronization is marked verified in the saved analysis."
            if verified is True
            else "Synchronization is **UNVERIFIED**; this timing comparison is not proof of contact."
        )
        timing_message = f"{timing_message}\n\n{verification_text}"
        if result.get("contact_status") is not None:
            timing_message += (
                "\n\nRecorded contact status (analysis output, not confirmed contact): "
                f"`{result['contact_status']}`."
            )
    return (
        str(staged_audio) if staged_audio else None,
        staged_waveform,
        staged_spikes,
        result,
        "  \n".join(status_parts),
        timing_message,
    )


def _path_from_result(
    result: dict[str, Any],
    keys: tuple[str, ...],
    project_root: Path,
    folder: Path,
) -> Path | None:
    for key in keys:
        value = result.get(key)
        if not isinstance(value, (str, os.PathLike)) or not str(value).strip():
            continue
        requested = Path(value).expanduser()
        candidates = (
            (requested,)
            if requested.is_absolute()
            else (folder / requested, project_root / requested)
        )
        match = next((candidate for candidate in candidates if candidate.is_file()), None)
        if match is not None:
            return match
    return None


def _hotspot_view(
    project_root: Path,
    media: MediaCache | None = None,
) -> tuple[Any, Any, Any, str, str]:
    media = media or MediaCache(project_root)
    folder = project_root / "outputs" / "virtual_hotspot"
    result, json_error = _read_result_json(folder / "hotspot_results.json")
    highlighted = folder / "virtual_hotspot.png"
    original: Path | None = None
    status_parts: list[str] = []
    summary = (
        "RGB-based simulation using manual region selection and Gaussian highlighting. "
        "This is not genuine thermal detection or confirmed contact."
    )
    if result is not None:
        original = _path_from_result(
            result,
            (
                "original_frame_path",
                "original_image_path",
                "original_image",
                "source_frame_path",
                "reference_image",
                "frame_path",
            ),
            project_root,
            folder,
        )
        reference_frame = result.get("reference_frame", result.get("frame"))
        timestamp = result.get(
            "timestamp_sec",
            result.get("reference_timestamp_sec", result.get("time_sec")),
        )
        if original is None:
            original = next(
                (
                    candidate
                    for candidate in (
                        folder / "original_frame.png",
                        folder / "original.png",
                        folder / "reference_frame.png",
                    )
                    if candidate.is_file()
                ),
                None,
            )
        if original is None:
            source_video = _path_from_result(
                result,
                ("video_path", "source_video", "original_video_path", "match_video"),
                project_root,
                folder,
            )
            configured_video = os.environ.get("CRICVISION_HOTSPOT_VIDEO")
            if source_video is None and configured_video:
                candidate = Path(configured_video).expanduser()
                if not candidate.is_absolute():
                    candidate = project_root / candidate
                if candidate.is_file():
                    source_video = candidate
            if source_video is None:
                source_video = next(
                    (
                        candidate
                        for candidate in (
                            folder / "match_video.mp4",
                            folder / "source_video.mp4",
                            project_root / "data" / "raw_videos" / "hotspot_match.mp4",
                        )
                        if candidate.is_file()
                    ),
                    None,
                )
            if source_video is not None and (reference_frame is not None or timestamp is not None):
                capture = cv2.VideoCapture(str(source_video))
                try:
                    fps = float(capture.get(cv2.CAP_PROP_FPS))
                    if reference_frame is not None:
                        frame_index = max(0, int(reference_frame))
                    elif fps > 0:
                        frame_index = max(0, round(float(timestamp) * fps))
                    else:
                        frame_index = 0
                    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                    success, image = capture.read()
                    if success:
                        image_folder = media.root / "images"
                        image_folder.mkdir(parents=True, exist_ok=True)
                        original_path = image_folder / "dashboard_reference_frame.png"
                        if cv2.imwrite(str(original_path), image):
                            original = original_path
                except (TypeError, ValueError, OSError, cv2.error):
                    original = None
                finally:
                    capture.release()
        region = result.get("estimated_region", result.get("region", "Unavailable"))
        summary += (
            f"\n\n**Estimated region:** `{region}`  \n"
            f"**Reference frame:** `{reference_frame if reference_frame is not None else 'Unavailable'}`  \n"
            f"**Timestamp:** `{timestamp if timestamp is not None else 'Unavailable'}`"
        )
        status_parts.append("Loaded hotspot_results.json.")
    elif json_error:
        status_parts.append(json_error)
    used_combined_fallback = original is None and highlighted.is_file()
    if used_combined_fallback:
        original = highlighted
    staged_original = _stage_image_for_display(
        media,
        original,
        "Virtual Hot Spot reference",
        status_parts,
    )
    staged_highlighted = _stage_image_for_display(
        media,
        highlighted if highlighted.is_file() else None,
        "virtual_hotspot.png",
        status_parts,
    )
    if used_combined_fallback and staged_original is not None:
        status_parts.append(
            "Separate reference frame unavailable; displaying the combined "
            "virtual_hotspot.png as the reference fallback."
        )
    elif staged_original is not None:
        status_parts.append("Separate match reference frame loaded.")
    else:
        status_parts.append(
            "Original frame unavailable. Provide a reference image or configure "
            "CRICVISION_HOTSPOT_VIDEO for the separate match video."
        )
    status_parts.append(
        "Highlighted image available."
        if staged_highlighted is not None
        else "virtual_hotspot.png not found."
    )
    return (
        staged_original,
        staged_highlighted,
        result,
        "  \n".join(status_parts),
        summary,
    )


def build_dashboard(
    project_root: str | Path | None = None,
    *,
    process_video_func: Callable[..., Any] | None = None,
) -> gr.Blocks:
    """Create the dashboard without requiring trained weights or real videos."""
    root = resolve_project_root(project_root)
    media_cache = MediaCache(root)
    snapshot = _project_snapshot(root)
    deliveries = snapshot["deliveries"]
    models = snapshot["models"]
    reviewed_deliveries = {
        delivery_id: record
        for delivery_id, record in deliveries.items()
        if delivery_id in REVIEWED_DELIVERY_IDS
    }
    delivery_choices = [
        (f"Delivery {delivery_id:02d}", f"delivery_{delivery_id:02d}")
        for delivery_id in deliveries
    ]
    reviewed_delivery_choices = [
        (f"Delivery {delivery_id:02d}", f"delivery_{delivery_id:02d}")
        for delivery_id in reviewed_deliveries
    ]
    model_choices = list(models)
    video_model_choices = [*model_choices, "Baseline"]

    real_source = snapshot["real_comparison"]
    if real_source.empty or not real_source["ADE"].notna().any():
        real_source = snapshot["real_eval"]
    metric_sources = {
        "Real aggregate": real_source,
        "Real per delivery": snapshot["real_eval"],
        "Synthetic": snapshot["synthetic"],
    }
    best_model, best_metric = _best_model(real_source)
    best_source = "real results"
    if best_model == "Unavailable":
        best_model, best_metric = _best_model(snapshot["synthetic"])
        best_source = "synthetic results" if best_model != "Unavailable" else "no saved results"
    dashboard_metrics = (
        snapshot["synthetic"]
        if best_source == "synthetic results"
        else real_source
    )
    initial_delivery = delivery_choices[0][1] if delivery_choices else None
    initial_reviewed_delivery = (
        reviewed_delivery_choices[0][1] if reviewed_delivery_choices else None
    )
    initial_model = (
        "Transformer"
        if "Transformer" in model_choices
        else model_choices[0]
        if model_choices
        else None
    )
    initial_video_model = initial_model or ("Baseline" if reviewed_delivery_choices else None)
    if initial_delivery and deliveries:
        initial_delivery_id = _delivery_id_from_choice(initial_delivery)
        initial_frame = (
            _preferred_delivery_frame(deliveries[initial_delivery_id])[1]
            if initial_delivery_id in deliveries
            else 0
        )
    else:
        initial_frame = 0
    loss_gallery: list[tuple[Any, str]] = []
    loss_image_issues: list[str] = []
    for path in snapshot["loss_images"]:
        try:
            image = media_cache.image(path)
        except (OSError, MediaError, ValueError) as error:
            loss_image_issues.append(f"{path.name}: {error}")
            continue
        if image is not None:
            loss_gallery.append((image, path.name))
    processor = process_video_func

    with gr.Blocks(title="CricVision AI") as app:
        gr.HTML(
            '<div class="cric-header"><h1>CricVision AI</h1>'
            "<p>Intelligent Cricket Analytics and DRS Simulation</p></div>"
        )
        with gr.Tabs():
            with gr.Tab("Dashboard"):
                with gr.Row():
                    gr.Number(
                        value=len(deliveries),
                        label="Total deliveries",
                        interactive=False,
                        elem_classes=["metric-card"],
                    )
                    gr.Number(
                        value=snapshot["total_frames"],
                        label="Total frames",
                        interactive=False,
                        elem_classes=["metric-card"],
                    )
                    gr.Number(
                        value=len(models),
                        label="Available prediction models",
                        interactive=False,
                        elem_classes=["metric-card"],
                    )
                    gr.Textbox(
                        value=f"{best_model} — {best_metric} ({best_source})",
                        label="Best performing model",
                        interactive=False,
                        elem_classes=["metric-card"],
                    )
                with gr.Row():
                    gr.Plot(
                        value=_metric_figure(
                            dashboard_metrics,
                            "ADE",
                            f"{best_source.title()} model comparison",
                        ),
                        label="Model performance comparison",
                    )
                    gr.Markdown(
                        "### Project overview\n"
                        "CricVision AI combines ball trajectory observations with "
                        "RNN, LSTM, Attention-LSTM, Transformer, and constant-velocity "
                        "baseline predictions. Real deliveries are evaluated separately "
                        "from synthetic training data.\n\n"
                        f"**Project root:** `{root}`\n\n"
                        f"**Available model files:** "
                        f"{', '.join(model_choices) if model_choices else 'None found'}",
                        elem_classes=["content-card"],
                    )

            with gr.Tab("Video Analysis"):
                gr.Markdown(
                    "Reviewed deliveries are the default and remain unchanged. New "
                    "uploads run in an isolated experimental folder."
                )
                analysis_mode = gr.Radio(
                    choices=[REVIEWED_MODE, EXPERIMENTAL_MODE],
                    value=REVIEWED_MODE,
                    label="Analysis mode",
                )
                with gr.Row():
                    reviewed_delivery = gr.Dropdown(
                        choices=reviewed_delivery_choices,
                        value=initial_reviewed_delivery,
                        label="Reviewed delivery",
                        allow_custom_value=False,
                    )
                    upload_input = gr.Video(
                        sources=["upload"],
                        label="Experimental video upload",
                        visible=False,
                    )
                tracking_mode = gr.Radio(
                    choices=["Automatic tracking", "Semi-automatic anchors"],
                    value="Automatic tracking",
                    label="Experimental tracking initialization",
                    visible=False,
                )
                tracking_config = gr.Textbox(
                    value="",
                    lines=5,
                    label="Semi-automatic tracking.json settings",
                    placeholder=(
                        '{"color":"red","anchors":{"2":[420,65],"3":[395,105]}}'
                    ),
                    visible=False,
                )
                with gr.Row():
                    video_model = gr.Dropdown(
                        choices=video_model_choices,
                        value=initial_video_model,
                        label="Prediction model",
                        allow_custom_value=False,
                    )
                    slow_motion = gr.Slider(
                        minimum=1,
                        maximum=8,
                        value=1,
                        step=0.5,
                        label="Slow motion (×)",
                    )
                analyze_button = gr.Button("Analyze delivery", variant="primary")
                analysis_status = gr.Markdown()
                with gr.Row():
                    original_video = gr.Video(label="Original video")
                    annotated_video = gr.Video(label="Annotated prediction video")
                with gr.Accordion(
                    "Embedded playback fallback for private proxy sessions",
                    open=False,
                ):
                    video_inline_fallback = gr.HTML(
                        '<p class="media-note">Analyze a delivery to prepare an '
                        "inline fallback for small videos.</p>"
                    )
                with gr.Row():
                    download_file = gr.File(label="Download processed video")
                    bounce_output = gr.Markdown()
                    error_output = gr.Markdown()
                with gr.Row():
                    tracking_coverage = gr.Number(
                        label="Experimental tracking coverage (%)",
                        interactive=False,
                    )
                    tracking_details = gr.Markdown()

                def set_analysis_mode(mode: str, tracking_choice: str):
                    experimental = mode == EXPERIMENTAL_MODE
                    return (
                        gr.update(visible=not experimental),
                        gr.update(visible=experimental),
                        gr.update(visible=experimental),
                        gr.update(
                            visible=(
                                experimental
                                and tracking_choice == "Semi-automatic anchors"
                            )
                        ),
                    )

                analysis_mode.change(
                    set_analysis_mode,
                    inputs=[analysis_mode, tracking_mode],
                    outputs=[
                        reviewed_delivery,
                        upload_input,
                        tracking_mode,
                        tracking_config,
                    ],
                )
                tracking_mode.change(
                    lambda mode: gr.update(visible=mode == "Semi-automatic anchors"),
                    inputs=[tracking_mode],
                    outputs=[tracking_config],
                )

                def analyze_delivery(
                    mode: str,
                    delivery_choice: str | None,
                    upload_path: str | None,
                    model_name: str | None,
                    slow_factor: float,
                    tracking_choice: str,
                    tracking_settings: str | None,
                ):
                    source_video: Path | None = None
                    try:
                        if model_name != "Baseline" and model_name not in models:
                            raise FileNotFoundError(
                                "No selected trained checkpoint is available."
                            )
                        if mode == EXPERIMENTAL_MODE:
                            if not upload_path:
                                raise FileNotFoundError("Upload a video for experimental analysis.")
                            video_processor = processor or _find_process_video()
                            if video_processor is None:
                                source_display = media_cache.video(upload_path)
                                return (
                                    "**Experimental processing unavailable:** Bilal's "
                                    "`process_video()` integration could not be imported.",
                                    str(source_display) if source_display else None,
                                    None,
                                    None,
                                    _video_fallback_html(source_display, None),
                                    "**Estimated bounce:** unavailable.",
                                    "**Prediction suppressed:** tracking did not run.",
                                    None,
                                    "No experimental output was created.",
                                )
                            config = (
                                _validate_tracking_config(tracking_settings)
                                if tracking_choice == "Semi-automatic anchors"
                                else None
                            )
                            result = _process_experimental_upload(
                                root,
                                upload_path,
                                video_processor,
                                models,
                                model_name,
                                float(slow_factor),
                                tracking_config=config,
                            )
                            source_display = media_cache.video(result["source_video"])
                            annotated_display = media_cache.video(
                                result["annotated_video"]
                            )
                            return (
                                result["status"],
                                str(source_display) if source_display else None,
                                str(annotated_display) if annotated_display else None,
                                str(annotated_display) if annotated_display else None,
                                _video_fallback_html(source_display, annotated_display),
                                result["bounce_message"],
                                result["prediction_message"],
                                result["coverage"],
                                result["tracking_details"],
                            )
                        if mode != REVIEWED_MODE:
                            raise ValueError("Select a supported analysis mode.")
                        delivery_id = _delivery_id_from_choice(delivery_choice)
                        if delivery_id is None or delivery_id not in reviewed_deliveries:
                            raise FileNotFoundError(
                                "Select one of the five reviewed deliveries."
                            )
                        record = reviewed_deliveries[delivery_id]
                        source_video = _video_for_delivery(root, delivery_id)
                        trajectory_path = record["trajectory"]
                        bounce_results = _bounce_results_with_coordinates(
                            record["bounce"] if record["bounce"].is_file() else None,
                            record["directory"],
                            delivery_id,
                        )
                        output_dir = (
                            root
                            / "outputs"
                            / "visualizations"
                            / "dashboard"
                            / f"delivery_{delivery_id:02d}"
                        )
                        if source_video is None or not source_video.is_file():
                            raise FileNotFoundError(
                                f"Original video not found for reviewed delivery "
                                f"{delivery_id}: {source_video}"
                            )
                        if not trajectory_path.is_file():
                            raise FileNotFoundError(
                                f"Trajectory CSV not found for reviewed delivery {delivery_id}."
                            )
                        model = (
                            "baseline"
                            if model_name == "Baseline"
                            else _load_model_once(str(models[model_name].resolve()))
                        )
                        predictors: dict[str, Any] = {model_name: model}
                        if model_name != "Baseline":
                            predictors["Baseline"] = "baseline"
                        artifacts = visualize_delivery(
                            video_path=source_video,
                            trajectory=trajectory_path,
                            predictors=predictors,
                            output_dir=output_dir,
                            delivery_id=delivery_id,
                            model_name=model_name,
                            bounce_results=bounce_results,
                            slow_motion_factor=float(slow_factor),
                        )
                        forecast = artifacts["prediction_records"][
                            artifacts["origin_frame"]
                        ][model_name]
                        point = artifacts.get("bounce_point")
                        bounce_frame = artifacts.get("bounce_frame")
                        if point is None:
                            bounce_text = "**Estimated bounce:** unavailable."
                        elif bounce_frame is None:
                            bounce_text = (
                                f"**Estimated bounce:** ({point[0]:.1f}, "
                                f"{point[1]:.1f}) px; event frame unavailable, "
                                "so its marker is suppressed."
                            )
                        else:
                            bounce_text = (
                                f"**Estimated bounce:** ({point[0]:.1f}, "
                                f"{point[1]:.1f}) px at frame {bounce_frame}."
                            )
                        error_text = (
                            f"**Prediction ADE:** "
                            f"{forecast['prediction_error_px']:.2f} px."
                            if forecast["prediction_error_px"] is not None
                            else "**Prediction ADE:** unavailable (no visible future targets)."
                        )
                        source_display = media_cache.video(source_video)
                        annotated_display = media_cache.video(
                            artifacts["annotated_video"]
                        )
                        return (
                            f"Reviewed delivery complete — Delivery {delivery_id:02d}, "
                            f"forecast origin {artifacts['origin_frame']}.",
                            str(source_display) if source_display else None,
                            str(annotated_display) if annotated_display else None,
                            str(annotated_display) if annotated_display else None,
                            _video_fallback_html(source_display, annotated_display),
                            bounce_text,
                            error_text,
                            None,
                            "Reviewed trajectory reused unchanged; no tracking rerun.",
                        )
                    except (
                        FileNotFoundError,
                        KeyError,
                        ModuleNotFoundError,
                        OSError,
                        TypeError,
                        ValueError,
                        RuntimeError,
                    ) as error:
                        original_path = (
                            upload_path
                            if mode == EXPERIMENTAL_MODE and upload_path
                            else str(source_video)
                            if source_video and source_video.is_file()
                            else None
                        )
                        try:
                            original = media_cache.video(original_path)
                        except (OSError, MediaError):
                            original = None
                        return (
                            f"**Analysis unavailable:** {error}",
                            str(original) if original else None,
                            None,
                            None,
                            _video_fallback_html(original, None),
                            "**Estimated bounce:** unavailable.",
                            "**Prediction unavailable.**",
                            None,
                            "Tracking details unavailable.",
                        )

                analyze_button.click(
                    analyze_delivery,
                    inputs=[
                        analysis_mode,
                        reviewed_delivery,
                        upload_input,
                        video_model,
                        slow_motion,
                        tracking_mode,
                        tracking_config,
                    ],
                    outputs=[
                        analysis_status,
                        original_video,
                        annotated_video,
                        download_file,
                        video_inline_fallback,
                        bounce_output,
                        error_output,
                        tracking_coverage,
                        tracking_details,
                    ],
                )

            with gr.Tab("Model Comparison"):
                with gr.Row():
                    metric_dataset = gr.Dropdown(
                        choices=list(metric_sources),
                        value="Real aggregate",
                        label="Evaluation dataset",
                    )
                    metric_name = gr.Dropdown(
                        choices=list(METRICS),
                        value="ADE",
                        label="Metric",
                    )
                comparison_plot = gr.Plot(
                    value=_metric_figure(real_source, "ADE", "Real model comparison"),
                    label="Interactive model comparison",
                )

                def update_metrics(dataset: str, metric: str):
                    return _metric_figure(
                        metric_sources.get(dataset, EMPTY_METRICS),
                        metric,
                        dataset,
                    )

                metric_dataset.change(
                    update_metrics,
                    inputs=[metric_dataset, metric_name],
                    outputs=[comparison_plot],
                )
                metric_name.change(
                    update_metrics,
                    inputs=[metric_dataset, metric_name],
                    outputs=[comparison_plot],
                )
                gr.Markdown("### Real evaluation results — per delivery")
                gr.Dataframe(
                    value=snapshot["real_eval_raw"],
                    label=snapshot["real_eval_status"] or "real_evaluation_results.csv",
                    interactive=False,
                )
                gr.Markdown("### Real evaluation results — model comparison")
                gr.Dataframe(
                    value=snapshot["real_comparison_raw"],
                    label=snapshot["real_comparison_status"] or "real_model_comparison.csv",
                    interactive=False,
                )
                gr.Markdown("### Synthetic test results")
                gr.Dataframe(
                    value=snapshot["synthetic_raw"],
                    label=snapshot["synthetic_status"] or "step8_synthetic_test_metrics.csv",
                    interactive=False,
                )
                gr.Plot(value=_loss_figure(root), label="Training loss histories")
                gr.Gallery(
                    value=loss_gallery,
                    label="Saved training loss graphs",
                    columns=3,
                    height=320,
                    type="pil",
                )
                if loss_image_issues:
                    gr.Markdown(
                        "**Some saved loss images could not be decoded:**\n"
                        + "\n".join(f"- {issue}" for issue in loss_image_issues)
                    )

            with gr.Tab("Trajectory Analytics"):
                with gr.Row():
                    analytics_delivery = gr.Dropdown(
                        choices=delivery_choices,
                        value=initial_delivery,
                        label="Delivery",
                    )
                    analytics_model = gr.Dropdown(
                        choices=model_choices,
                        value=initial_model,
                        label="Prediction model",
                    )
                    analytics_frame = gr.Slider(
                        minimum=0,
                        maximum=_max_delivery_frame(deliveries),
                        value=initial_frame,
                        step=1,
                        label="Forecast origin frame",
                    )
                analytics_button = gr.Button(
                    "Reload trajectory analytics",
                    variant="secondary",
                )
                analytics_status = gr.Markdown()
                trajectory_plot = gr.Plot(label="Actual versus predicted trajectory")
                with gr.Row():
                    x_plot = gr.Plot(label="X coordinate")
                    y_plot = gr.Plot(label="Y coordinate")
                attention_image = gr.Image(
                    label="Attention heatmap",
                    type="pil",
                )

                def update_frame_range(delivery_choice: str | None):
                    delivery_id = _delivery_id_from_choice(delivery_choice)
                    if delivery_id not in deliveries:
                        return gr.update(minimum=0, maximum=1, value=0, step=1)
                    maximum, preferred = _preferred_delivery_frame(
                        deliveries[delivery_id]
                    )
                    return gr.update(
                        minimum=0,
                        maximum=max(maximum, 1),
                        value=preferred,
                        step=1,
                    )

                def show_analytics(
                    delivery_choice: str | None,
                    frame_value: float,
                    model_name: str | None,
                ):
                    try:
                        delivery_id = _delivery_id_from_choice(delivery_choice)
                        if delivery_id not in deliveries:
                            raise FileNotFoundError("No processed delivery is selected.")
                        if model_name not in models:
                            raise FileNotFoundError("No selected trained model is available.")
                        selected = _selected_forecast(
                            root,
                            deliveries,
                            models,
                            delivery_id,
                            model_name,
                            frame_value,
                        )
                        width = selected["width"]
                        height = selected["height"]
                        origin = selected["origin"]
                        selected_forecast = selected["forecast"]
                        model = selected["model"]
                        xy, x_chart, y_chart = _plot_trajectory_analytics(
                            selected_forecast,
                            selected["bounce_point"],
                            selected["bounce_frame"],
                        )
                        attention_file = None
                        attention_message = "Attention map unavailable for this model."
                        if model_name in {"Attention-LSTM", "Transformer"}:
                            mask = np.asarray(selected_forecast["input_mask"], dtype=bool)
                            coordinates = np.asarray(
                                selected_forecast["input_coordinates"],
                                dtype=np.float32,
                            )
                            normalized = np.zeros_like(coordinates)
                            normalized[mask] = coordinates[mask] / np.asarray(
                                [width - 1, height - 1],
                                dtype=np.float32,
                            )
                            predict_normalized_batch(
                                model,
                                normalized[None, ...],
                                mask[None, ...],
                            )
                            weights = getattr(model, "attention_weights", None)
                            if weights is not None:
                                from src.prediction.evaluate import plot_attention_heatmap

                                attention_path = (
                                    root
                                    / "outputs"
                                    / "visualizations"
                                    / "dashboard"
                                    / f"delivery_{delivery_id:02d}_{_normalize_key(model_name)}_attention.png"
                                )
                                attention_file = plot_attention_heatmap(
                                    weights,
                                    attention_path,
                                    sample_index=0,
                                    layer=0,
                                    head=0,
                                )
                                attention_message = "Attention heatmap generated from the selected input window."
                        attention_image_value = (
                            media_cache.image(attention_file)
                            if attention_file is not None
                            else None
                        )
                        error = selected_forecast["prediction_error_px"]
                        error_message = (
                            f"Using origin frame {origin}. Pixel-space ADE: "
                            f"{error:.2f} px."
                            if error is not None
                            else f"Using origin frame {origin}. No visible future targets for ADE."
                        )
                        return (
                            error_message + " " + attention_message,
                            xy,
                            x_chart,
                            y_chart,
                            attention_image_value,
                        )
                    except (
                        FileNotFoundError,
                        KeyError,
                        OSError,
                        TypeError,
                        ValueError,
                        RuntimeError,
                    ) as error:
                        blank = _empty_figure(str(error))
                        return f"**Analytics unavailable:** {error}", blank, blank, blank, None

                def load_selected_delivery_analytics(
                    delivery_choice: str | None,
                    model_name: str | None,
                ):
                    slider_update = update_frame_range(delivery_choice)
                    frame_value = slider_update.get("value", 0)
                    outputs = show_analytics(
                        delivery_choice,
                        frame_value,
                        model_name,
                    )
                    return slider_update, *outputs

                analytics_delivery.change(
                    load_selected_delivery_analytics,
                    inputs=[analytics_delivery, analytics_model],
                    outputs=[
                        analytics_frame,
                        analytics_status,
                        trajectory_plot,
                        x_plot,
                        y_plot,
                        attention_image,
                    ],
                )
                app.load(
                    load_selected_delivery_analytics,
                    inputs=[analytics_delivery, analytics_model],
                    outputs=[
                        analytics_frame,
                        analytics_status,
                        trajectory_plot,
                        x_plot,
                        y_plot,
                        attention_image,
                    ],
                )
                analytics_frame.change(
                    show_analytics,
                    inputs=[analytics_delivery, analytics_frame, analytics_model],
                    outputs=[
                        analytics_status,
                        trajectory_plot,
                        x_plot,
                        y_plot,
                        attention_image,
                    ],
                )
                analytics_model.change(
                    show_analytics,
                    inputs=[analytics_delivery, analytics_frame, analytics_model],
                    outputs=[
                        analytics_status,
                        trajectory_plot,
                        x_plot,
                        y_plot,
                        attention_image,
                    ],
                )
                analytics_button.click(
                    show_analytics,
                    inputs=[analytics_delivery, analytics_frame, analytics_model],
                    outputs=[
                        analytics_status,
                        trajectory_plot,
                        x_plot,
                        y_plot,
                        attention_image,
                    ],
                )

            with gr.Tab("DRS Simulation"):
                gr.Markdown(
                    "These demonstrations are separate from validated model metrics. "
                    "Saved UltraEdge and Virtual Hot Spot outputs are displayed as "
                    "provided; neither confirms contact or a review outcome."
                )
                ultraedge_initial = _ultraedge_view(root, media_cache)
                gr.Markdown("## UltraEdge — saved audio analysis")
                ultraedge_refresh = gr.Button("Refresh DRS demonstration files")
                with gr.Row():
                    ultraedge_audio = gr.Audio(
                        value=ultraedge_initial[0],
                        type="filepath",
                        label="Original audio",
                        interactive=False,
                    )
                    with gr.Column():
                        ultraedge_waveform = gr.Image(
                            value=ultraedge_initial[1],
                            type="pil",
                            label="Audio waveform",
                        )
                        ultraedge_spikes = gr.Image(
                            value=ultraedge_initial[2],
                            type="pil",
                            label="Spike detection",
                        )
                with gr.Accordion(
                    "Embedded audio fallback for private proxy sessions",
                    open=False,
                ):
                    ultraedge_audio_fallback = gr.HTML(
                        embedded_media_html(ultraedge_initial[0], "audio")
                        if ultraedge_initial[0]
                        else '<p class="media-note">Audio playback is unavailable.</p>'
                    )
                ultraedge_status = gr.Markdown(ultraedge_initial[4])
                ultraedge_timing = gr.Markdown(ultraedge_initial[5])
                ultraedge_results = gr.JSON(
                    value=ultraedge_initial[3],
                    label="Recorded edge analysis (source JSON)",
                )

                hotspot_initial = _hotspot_view(root, media_cache)
                gr.Markdown("## Virtual Hot Spot — separate match demonstration")
                gr.Markdown(
                    "RGB-based simulation using manual region selection and Gaussian "
                    "highlighting; not genuine thermal detection or confirmed contact."
                )
                with gr.Row():
                    hotspot_original = gr.Image(
                        value=hotspot_initial[0],
                        type="pil",
                        label="Original reference frame or combined-image fallback",
                    )
                    hotspot_highlighted = gr.Image(
                        value=hotspot_initial[1],
                        type="pil",
                        label="RGB-highlighted simulation",
                    )
                hotspot_status = gr.Markdown(hotspot_initial[3])
                hotspot_summary = gr.Markdown(hotspot_initial[4])
                hotspot_results = gr.JSON(
                    value=hotspot_initial[2],
                    label="Recorded Hot Spot analysis (source JSON)",
                )

                def refresh_drs_views():
                    ultraedge = _ultraedge_view(root, media_cache)
                    hotspot = _hotspot_view(root, media_cache)
                    return (
                        *ultraedge,
                        (
                            embedded_media_html(ultraedge[0], "audio")
                            if ultraedge[0]
                            else '<p class="media-note">Audio playback is unavailable.</p>'
                        ),
                        *hotspot,
                    )

                ultraedge_refresh.click(
                    refresh_drs_views,
                    outputs=[
                        ultraedge_audio,
                        ultraedge_waveform,
                        ultraedge_spikes,
                        ultraedge_results,
                        ultraedge_status,
                        ultraedge_timing,
                        ultraedge_audio_fallback,
                        hotspot_original,
                        hotspot_highlighted,
                        hotspot_results,
                        hotspot_status,
                        hotspot_summary,
                    ],
                )

                gr.Markdown("## Interactive 3D trajectory and replay")
                gr.Markdown(
                    "Depth is illustrative and not calibrated from camera geometry. "
                    "Choose **Replay** in the Plotly chart to animate the observed and predicted path."
                )
                simulation_models = [*model_choices, "Baseline"]
                with gr.Row():
                    simulation_delivery = gr.Dropdown(
                        choices=delivery_choices,
                        value=initial_delivery,
                        label="Simulation delivery",
                    )
                    simulation_model = gr.Dropdown(
                        choices=simulation_models,
                        value=initial_model if initial_model else (
                            "Baseline" if delivery_choices else None
                        ),
                        label="Simulation model",
                    )
                    simulation_frame = gr.Slider(
                        minimum=0,
                        maximum=_max_delivery_frame(deliveries),
                        value=0,
                        step=1,
                        label="Forecast origin frame",
                    )
                lbw_alignment = gr.Slider(
                    minimum=0.2,
                    maximum=0.8,
                    value=0.5,
                    step=0.01,
                    label="Illustrative stump alignment (normalized image X)",
                )
                simulation_button = gr.Button(
                    "Generate 3D and LBW simulations",
                    variant="primary",
                )
                simulation_status = gr.Markdown()
                simulation_3d_plot = gr.Plot(label="Approximate 3D trajectory")
                gr.Markdown(
                    "## Experimental LBW simulation\n"
                    "Uses configurable, normalized image-space wicket geometry. "
                    "It is not an official LBW decision and has no validated accuracy."
                )
                lbw_result = gr.JSON(label="Illustrative simulation output")
                lbw_plot = gr.Plot(label="Predicted path and illustrative wicket geometry")

                def update_simulation_frame_range(delivery_choice: str | None):
                    delivery_id = _delivery_id_from_choice(delivery_choice)
                    if delivery_id not in deliveries:
                        return gr.update(minimum=0, maximum=1, value=0, step=1)
                    try:
                        maximum = int(
                            pd.read_csv(deliveries[delivery_id]["trajectory"])["frame"].max()
                        )
                    except (OSError, ValueError, KeyError, pd.errors.ParserError):
                        maximum = 0
                    return gr.update(
                        minimum=0,
                        maximum=max(maximum, 1),
                        value=0,
                        step=1,
                    )

                simulation_delivery.change(
                    update_simulation_frame_range,
                    inputs=[simulation_delivery],
                    outputs=[simulation_frame],
                )

                def show_drs_simulation(
                    delivery_choice: str | None,
                    model_name: str | None,
                    frame_value: float,
                    stump_alignment: float,
                ):
                    try:
                        delivery_id = _delivery_id_from_choice(delivery_choice)
                        if delivery_id is None:
                            raise FileNotFoundError("No simulation delivery is selected.")
                        if not model_name:
                            raise FileNotFoundError("No simulation model is selected.")
                        selected = _selected_forecast(
                            root,
                            deliveries,
                            models,
                            delivery_id,
                            model_name,
                            frame_value,
                        )
                        forecast = selected["forecast"]
                        width, height = selected["width"], selected["height"]
                        scale = np.asarray([width - 1, height - 1], dtype=np.float32)
                        observed_pixels = np.asarray(
                            forecast["input_coordinates"],
                            dtype=np.float32,
                        )
                        observed_mask = np.asarray(forecast["input_mask"], dtype=bool)
                        observed_normalized = np.zeros_like(observed_pixels)
                        observed_normalized[observed_mask] = (
                            observed_pixels[observed_mask] / scale
                        )
                        predicted_normalized = np.asarray(
                            forecast["predicted_coordinates"],
                            dtype=np.float32,
                        ) / scale
                        bounce_point = selected["bounce_point"]
                        bounce_frame = selected["bounce_frame"]
                        if bounce_point is None or bounce_frame is None:
                            normalized_bounce = None
                            visible_bounce_frame = None
                        else:
                            normalized_bounce = (
                                float(bounce_point[0] / (width - 1)),
                                float(bounce_point[1] / (height - 1)),
                            )
                            visible_bounce_frame = int(bounce_frame)
                        figure_3d = build_trajectory_3d_figure(
                            observed_normalized,
                            observed_mask,
                            predicted_normalized,
                            observed_frames=forecast["input_frames"],
                            predicted_frames=forecast["actual_frames"],
                            bounce_point=normalized_bounce,
                            bounce_frame=visible_bounce_frame,
                            delivery_id=delivery_id,
                            model_name=model_name,
                        )
                        lbw_output, figure_lbw = simulate_lbw(
                            predicted_normalized,
                            stump_alignment=float(stump_alignment),
                        )
                        status = (
                            f"Delivery {delivery_id:02d}, {model_name}, forecast origin "
                            f"frame {selected['origin']}. Coordinates are normalized "
                            "from observed inputs and model predictions only."
                        )
                        return status, figure_3d, lbw_output, figure_lbw
                    except (
                        FileNotFoundError,
                        KeyError,
                        OSError,
                        TypeError,
                        ValueError,
                        RuntimeError,
                    ) as error:
                        blank = _empty_figure(str(error))
                        return (
                            f"**Simulation unavailable:** {error}",
                            blank,
                            {
                                "status": "insufficient data",
                                "reason": str(error),
                                "disclaimer": (
                                    "Illustrative only; not an official LBW decision."
                                ),
                            },
                            blank,
                        )

                simulation_button.click(
                    show_drs_simulation,
                    inputs=[
                        simulation_delivery,
                        simulation_model,
                        simulation_frame,
                        lbw_alignment,
                    ],
                    outputs=[
                        simulation_status,
                        simulation_3d_plot,
                        lbw_result,
                        lbw_plot,
                    ],
                )

    return app


def launch_dashboard(
    project_root: str | Path | None = None,
    *,
    server_name: str = "127.0.0.1",
    server_port: int = 7860,
    root_path: str | None = None,
    prevent_thread_lock: bool = True,
    open_browser: bool = False,
):
    """Launch privately and allow Gradio to serve only staged display media."""
    root = resolve_project_root(project_root)
    dashboard = build_dashboard(root)
    return dashboard.queue().launch(
        share=False,
        server_name=server_name,
        server_port=server_port,
        root_path=root_path,
        allowed_paths=MediaCache(root).allowed_paths,
        prevent_thread_lock=prevent_thread_lock,
        inbrowser=open_browser,
        theme=gr.themes.Soft(
            primary_hue="emerald",
            secondary_hue="cyan",
            neutral_hue="slate",
        ),
        css=NORMALIZE_CSS,
    )


if __name__ == "__main__":
    launch_dashboard(prevent_thread_lock=False, open_browser=True)
