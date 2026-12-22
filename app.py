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
    """Load each checkpoint once per process."""
    return load_trained_model(checkpoint_path)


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


def build_dashboard(
    project_root: str | Path | None = None,
    *,
    process_video_func: Callable[..., Any] | None = None,
) -> gr.Blocks:
    """Create the dashboard without requiring trained weights or real videos."""
    root = resolve_project_root(project_root)
    snapshot = _project_snapshot(root)
    deliveries = snapshot["deliveries"]
    models = snapshot["models"]
    delivery_choices = [
        (f"Delivery {delivery_id:02d}", f"delivery_{delivery_id:02d}")
        for delivery_id in deliveries
    ]
    model_choices = list(models)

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
    initial_model = model_choices[0] if model_choices else None
    loss_gallery = [
        (str(path), path.name)
        for path in snapshot["loss_images"]
    ]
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
                    "Choose a processed delivery or upload a new clip. Upload analysis "
                    "uses Bilal's `process_video()` integration when available."
                )
                with gr.Row():
                    delivery_input = gr.Dropdown(
                        choices=delivery_choices,
                        value=initial_delivery,
                        label="Existing delivery",
                        allow_custom_value=False,
                    )
                    upload_input = gr.Video(
                        sources=["upload"],
                        label="Upload new cricket video (optional)",
                    )
                with gr.Row():
                    video_model = gr.Dropdown(
                        choices=model_choices,
                        value=initial_model,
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
                with gr.Row():
                    download_file = gr.File(label="Download processed video")
                    bounce_output = gr.Markdown()
                    error_output = gr.Markdown()

                def analyze_delivery(
                    delivery_choice: str | None,
                    upload_path: str | None,
                    model_name: str | None,
                    slow_factor: float,
                ):
                    source_video: Path | None = None
                    trajectory_path: Path | None = None
                    bounce_results: Any = None
                    delivery_id: int | None = None
                    output_dir: Path
                    try:
                        if model_name not in models:
                            raise FileNotFoundError(
                                "No selected trained checkpoint is available."
                            )
                        if upload_path:
                            upload = Path(upload_path)
                            if not upload.is_file():
                                raise FileNotFoundError(f"Uploaded file not found: {upload}")
                            video_processor = processor or _find_process_video()
                            if video_processor is None:
                                return (
                                    "Automatic upload processing is pending Bilal's "
                                    "`process_video()` integration.",
                                    str(upload),
                                    None,
                                    None,
                                    "Bounce coordinates unavailable until processing completes.",
                                    "Prediction error unavailable.",
                                )
                            delivery_id = 1
                            output_dir = (
                                root
                                / "outputs"
                                / "dashboard_uploads"
                                / uuid.uuid4().hex
                            )
                            output_dir.mkdir(parents=True, exist_ok=True)
                            source_video = output_dir / f"input{upload.suffix.lower() or '.mp4'}"
                            shutil.copy2(upload, source_video)
                            processing_result = video_processor(
                                str(source_video),
                                str(output_dir),
                                delivery_id=delivery_id,
                            )
                            if not isinstance(processing_result, dict):
                                raise ValueError(
                                    "process_video() must return a dictionary of output paths."
                                )
                            trajectory_path = _resolve_result_path(
                                processing_result.get("trajectory_csv"),
                                output_dir,
                            )
                            bounce_value = processing_result.get("bounce_results")
                            bounce_results = _resolve_result_path(bounce_value, output_dir)
                            if bounce_results is None and isinstance(bounce_value, dict):
                                bounce_results = bounce_value
                            if trajectory_path is None:
                                returned_video = _resolve_result_path(
                                    processing_result.get("annotated_video"),
                                    output_dir,
                                )
                                return (
                                    "Video processing completed, but no trajectory CSV "
                                    "was returned; prediction overlay is unavailable.",
                                    str(source_video),
                                    str(returned_video) if returned_video else None,
                                    str(returned_video) if returned_video else None,
                                    "Bounce coordinates unavailable.",
                                    "Prediction error unavailable.",
                                )
                        else:
                            delivery_id = _delivery_id_from_choice(delivery_choice)
                            if delivery_id is None or delivery_id not in deliveries:
                                raise FileNotFoundError(
                                    "Select an existing delivery or upload a video."
                                )
                            record = deliveries[delivery_id]
                            source_video = _video_for_delivery(root, delivery_id)
                            trajectory_path = record["trajectory"]
                            bounce_results = record["bounce"] if record["bounce"].is_file() else None
                            output_dir = (
                                root
                                / "outputs"
                                / "visualizations"
                                / "dashboard"
                                / f"delivery_{delivery_id:02d}"
                            )
                        if source_video is None or not source_video.is_file():
                            raise FileNotFoundError(
                                f"Original video not found for delivery {delivery_id}: "
                                f"{source_video}"
                            )
                        if trajectory_path is None or not trajectory_path.is_file():
                            raise FileNotFoundError(
                                f"Trajectory CSV not found for delivery {delivery_id}."
                            )

                        model = _load_model_once(str(models[model_name].resolve()))
                        artifacts = visualize_delivery(
                            video_path=source_video,
                            trajectory=trajectory_path,
                            predictors={model_name: model, "Baseline": "baseline"},
                            output_dir=output_dir,
                            delivery_id=delivery_id,
                            model_name=model_name,
                            bounce_results=bounce_results,
                            slow_motion_factor=float(slow_factor),
                        )
                        record = artifacts["prediction_records"][artifacts["origin_frame"]][
                            model_name
                        ]
                        point = artifacts.get("bounce_point")
                        if point is None:
                            bounce_text = "**Estimated bounce:** unavailable"
                        elif artifacts.get("bounce_frame") is None:
                            bounce_text = (
                                f"**Estimated bounce:** ({point[0]:.1f}, "
                                f"{point[1]:.1f}) px; event frame unavailable, "
                                "so the marker is suppressed."
                            )
                        else:
                            bounce_text = (
                                f"**Estimated bounce:** ({point[0]:.1f}, "
                                f"{point[1]:.1f}) px at frame "
                                f"{artifacts['bounce_frame']}"
                            )
                        error_text = (
                            f"**Prediction ADE:** {record['prediction_error_px']:.2f} px"
                            if record["prediction_error_px"] is not None
                            else "**Prediction ADE:** unavailable (no visible future targets)"
                        )
                        return (
                            f"Analysis complete — Delivery {delivery_id:02d}, "
                            f"forecast origin {artifacts['origin_frame']}.",
                            str(source_video),
                            str(artifacts["annotated_video"]),
                            str(artifacts["annotated_video"]),
                            bounce_text,
                            error_text,
                        )
                    except (
                        FileNotFoundError,
                        KeyError,
                        OSError,
                        TypeError,
                        ValueError,
                        RuntimeError,
                    ) as error:
                        return (
                            f"**Analysis unavailable:** {error}",
                            str(source_video) if source_video and source_video.is_file() else None,
                            None,
                            None,
                            "**Estimated bounce:** unavailable",
                            "**Prediction ADE:** unavailable",
                        )

                analyze_button.click(
                    analyze_delivery,
                    inputs=[delivery_input, upload_input, video_model, slow_motion],
                    outputs=[
                        analysis_status,
                        original_video,
                        annotated_video,
                        download_file,
                        bounce_output,
                        error_output,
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
                    type="filepath",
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
                        value=0,
                        step=1,
                        label="Forecast origin frame",
                    )
                analytics_button = gr.Button("Load trajectory analytics")
                analytics_status = gr.Markdown()
                trajectory_plot = gr.Plot(label="Actual versus predicted trajectory")
                with gr.Row():
                    x_plot = gr.Plot(label="X coordinate")
                    y_plot = gr.Plot(label="Y coordinate")
                attention_image = gr.Image(
                    label="Attention heatmap",
                    type="filepath",
                )

                def update_frame_range(delivery_choice: str | None):
                    delivery_id = _delivery_id_from_choice(delivery_choice)
                    if delivery_id not in deliveries:
                        return gr.update(minimum=0, maximum=1, value=0, step=1)
                    trajectory_path = deliveries[delivery_id]["trajectory"]
                    try:
                        maximum = int(pd.read_csv(trajectory_path)["frame"].max())
                    except (OSError, ValueError, KeyError, pd.errors.ParserError):
                        maximum = 0
                    return gr.update(
                        minimum=0,
                        maximum=max(maximum, 1),
                        value=0,
                        step=1,
                    )

                analytics_delivery.change(
                    update_frame_range,
                    inputs=[analytics_delivery],
                    outputs=[analytics_frame],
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
                        record = deliveries[delivery_id]
                        width, height = _load_video_dimensions(
                            record["metadata"],
                            _video_for_delivery(root, delivery_id),
                        )
                        model = _load_model_once(str(models[model_name].resolve()))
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
                            key=lambda candidate: abs(candidate - int(frame_value)),
                        )
                        selected_forecast = forecasts[origin][model_name]
                        point, bounce_frame = load_bounce_event(
                            record["bounce"] if record["bounce"].is_file() else None,
                            delivery_id,
                        )
                        xy, x_chart, y_chart = _plot_trajectory_analytics(
                            selected_forecast,
                            point,
                            bounce_frame,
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
                            str(attention_file) if attention_file else None,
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
                    "DRS integrations are shown only when supported by real project "
                    "outputs. No unavailable signal or decision is simulated."
                )
                with gr.Row():
                    gr.HTML(
                        '<div class="drs-card"><h3>UltraEdge</h3>'
                        '<span class="pending-pill">Pending integration</span>'
                        "<p>Requires synchronized audio and ball-contact analysis.</p></div>"
                    )
                    gr.HTML(
                        '<div class="drs-card"><h3>Virtual Hot Spot</h3>'
                        '<span class="pending-pill">Pending integration</span>'
                        "<p>Thermal/contact evidence is not available in the current pipeline.</p></div>"
                    )
                with gr.Row():
                    gr.HTML(
                        '<div class="drs-card"><h3>Illustrative 3D trajectory</h3>'
                        '<span class="pending-pill">Pending integration</span>'
                        "<p>The 3D visualization module has no implemented renderer yet.</p></div>"
                    )
                    gr.HTML(
                        '<div class="drs-card"><h3>LBW simulation</h3>'
                        '<span class="pending-pill">Pending integration</span>'
                        "<p>No calibrated pitch, impact, or wicket geometry is connected.</p></div>"
                    )

    return app


if __name__ == "__main__":
    demo = build_dashboard()
    demo.queue().launch(
        share=False,
        theme=gr.themes.Soft(
            primary_hue="emerald",
            secondary_hue="cyan",
            neutral_hue="slate",
        ),
        css=NORMALIZE_CSS,
    )
