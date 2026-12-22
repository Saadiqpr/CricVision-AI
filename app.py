"""CricVision AI Gradio dashboard."""

from __future__ import annotations

import importlib
import hashlib
import html
import json
import os
import re
import shutil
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
  --cric-navy: #07111F;
  --cric-secondary: #0D1B2A;
  --cric-card: #112338;
  --cric-emerald: #00D4A0;
  --cric-cyan: #22D3EE;
  --cric-prediction: #FF4D67;
  --cric-warning: #FFB020;
  --cric-text: #F1F5F9;
  --cric-muted: #94A3B8;
  --cric-line: rgba(148, 163, 184, .14);
}
body, .gradio-container {
  background: var(--cric-navy) !important;
  color: var(--cric-text) !important;
  font-family: Inter, "Segoe UI", ui-sans-serif, system-ui, sans-serif;
}
.gradio-container {
  max-width: 1540px !important;
  padding: 14px 22px 30px !important;
}
.tabs { border-color: transparent !important; }
.tab-nav {
  position: sticky;
  top: 0;
  z-index: 20;
  display: flex !important;
  gap: 7px;
  padding: 8px;
  margin: 0 0 14px;
  overflow-x: auto;
  background: rgba(13, 27, 42, .94);
  border: 1px solid var(--cric-line);
  border-radius: 15px;
  backdrop-filter: blur(14px);
}
.tab-nav button {
  flex: 1 0 auto;
  min-height: 40px;
  padding: 8px 14px !important;
  color: var(--cric-muted) !important;
  border: 1px solid transparent !important;
  border-radius: 10px !important;
  font-size: .9rem !important;
  font-weight: 650 !important;
  transition: background .18s ease, color .18s ease, border-color .18s ease;
}
.tab-nav button:hover { color: var(--cric-text) !important; background: #112338 !important; }
.tab-nav button.selected {
  color: var(--cric-emerald) !important;
  border-color: rgba(0, 212, 160, .24) !important;
  background: rgba(0, 212, 160, .09) !important;
}
.block, .panel, .form {
  background: var(--cric-secondary) !important;
  border-color: var(--cric-line) !important;
  border-radius: 14px !important;
}
.cric-header {
  display: flex;
  align-items: center;
  gap: 15px;
  min-height: 58px;
  padding: 8px 4px 13px;
  margin: 0 0 3px;
}
.cric-mark {
  width: 42px; height: 42px; flex: 0 0 42px;
  filter: drop-shadow(0 0 12px rgba(0, 212, 160, .22));
}
.cric-brand h1 { margin: 0; color: var(--cric-text); font-size: 1.32rem; letter-spacing: -.025em; }
.cric-brand p { color: var(--cric-muted); font-size: .84rem; margin: 3px 0 0; }
.active-context {
  margin: 0 0 14px !important;
  padding: 9px 13px !important;
  border: 1px solid var(--cric-line);
  border-radius: 11px;
  background: rgba(13, 27, 42, .78);
  color: var(--cric-muted) !important;
  font-size: .84rem;
}
.section-heading { margin: 2px 0 8px !important; color: var(--cric-text) !important; }
.section-caption { color: var(--cric-muted) !important; font-size: .88rem; margin: 0 0 10px !important; }
.metric-card, .content-card {
  background: var(--cric-card) !important;
  border: 1px solid var(--cric-line) !important;
  border-radius: 15px !important;
  padding: 12px !important;
}
.metric-card { min-height: 86px; }
.metric-card label, .muted { color: var(--cric-muted) !important; font-size: .78rem !important; }
.content-card {
  box-shadow: 0 10px 24px rgba(0, 0, 0, .16);
}
.content-card h2, .content-card h3 {
  color: var(--cric-text) !important;
  letter-spacing: -.01em;
}
.prose a { color: var(--cric-cyan) !important; }
input, textarea, select {
  background: #091725 !important;
  border-color: var(--cric-line) !important;
  color: var(--cric-text) !important;
}
button.primary {
  background: linear-gradient(105deg, #00B987, #00D4A0) !important;
  border: 0 !important;
  color: #041710 !important;
  font-weight: 700 !important;
}
.secondary { border-color: var(--cric-line) !important; }
.status-good { color: var(--cric-emerald) !important; }
.status-warn { color: var(--cric-warning) !important; }
.status-muted { color: var(--cric-muted) !important; }
.cric-readiness {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
  gap: 8px;
}
.cric-ready-item {
  padding: 9px 11px;
  border: 1px solid var(--cric-line);
  border-radius: 10px;
  background: rgba(17, 35, 56, .72);
  font-size: .82rem;
}
.cric-ready-item strong { display: block; color: var(--cric-text); margin-bottom: 3px; }
.cric-ready-item span { color: var(--cric-muted); }
.cric-warning {
  border-left: 3px solid var(--cric-warning);
  background: rgba(255, 176, 32, .07);
  color: var(--cric-text);
  padding: 10px 12px;
  border-radius: 8px;
}
.pending-pill {
  display: inline-block; border: 1px solid #456071; border-radius: 999px;
  color: var(--cric-muted); padding: 4px 10px; font-size: .78rem;
}
.media-note {
  color: var(--cric-muted);
  border-left: 3px solid var(--cric-emerald);
  padding: 8px 12px;
  background: var(--cric-secondary);
}
.drs-card {
  background: var(--cric-card); border: 1px solid var(--cric-line); border-radius: 14px;
  padding: 14px; min-height: 96px; margin: 4px 0;
}
.drs-card h3 { margin: 0 0 5px; font-size: .91rem; }
.drs-card p { margin: 0; color: var(--cric-muted); font-size: .82rem; }
.gradio-container .wrap { gap: 10px !important; }
.gradio-container .prose { line-height: 1.45; }
.gradio-container label { color: var(--cric-muted) !important; }
.gradio-container .plot-container { border: 1px solid var(--cric-line); border-radius: 12px; overflow: hidden; }
.gradio-container .dataframe { border-radius: 10px; overflow: hidden; }
.gradio-container input[type="range"] { accent-color: var(--cric-emerald); }
.gradio-container button:focus-visible, .gradio-container input:focus-visible {
  outline: 2px solid var(--cric-cyan) !important;
  outline-offset: 2px;
}
@media (max-width: 760px) {
  .gradio-container { padding: 8px 10px 22px !important; }
  .tab-nav button { flex: 0 0 auto; }
  .cric-header { min-height: 48px; }
  .metric-card { min-height: 76px; }
}
@media (max-width: 1366px) and (min-width: 761px) {
  .gradio-container { padding-left: 16px !important; padding-right: 16px !important; }
  .tab-nav button { padding-left: 10px !important; padding-right: 10px !important; }
}
"""
MEDIA_SYNC_HEAD = """
<script>
(() => {
  const attach = () => {
    const video = document.querySelector("#active-video-sync video");
    const audio = document.querySelector("#active-audio-sync audio");
    if (!video || !audio || video.dataset.cricvisionSync) return;
    video.dataset.cricvisionSync = "true";
    const offsetNode = document.querySelector("#active-media-sync-offset");
    const getOffset = () => {
      const parsed = Number(offsetNode?.dataset.offset);
      return Number.isFinite(parsed) ? parsed : 0;
    };
    const sync = () => {
      const audioTime = Math.max(0, video.currentTime - getOffset());
      if (Number.isFinite(audio.duration) && Math.abs(audio.currentTime - audioTime) > 0.2) {
        audio.currentTime = Math.min(audioTime, audio.duration);
      }
      const plot = document.querySelector("#active-audio-waveform .js-plotly-plot");
      if (plot && window.Plotly && plot.layout?.shapes?.length) {
        window.Plotly.relayout(plot, {
          "shapes[0].x0": video.currentTime,
          "shapes[0].x1": video.currentTime
        });
      }
      const readout = document.querySelector("#active-playback-readout");
      if (readout) readout.textContent = `Video ${video.currentTime.toFixed(2)} s`;
    };
    video.addEventListener("play", () => { if (audio.paused) audio.play().catch(() => {}); });
    audio.addEventListener("play", () => { if (video.paused) video.play().catch(() => {}); });
    video.addEventListener("pause", () => { if (!audio.paused) audio.pause(); });
    audio.addEventListener("pause", () => { if (!video.paused) video.pause(); });
    video.addEventListener("seeking", sync);
    video.addEventListener("timeupdate", sync);
    audio.addEventListener("seeking", () => {
      if (Number.isFinite(audio.currentTime)) {
        video.currentTime = Math.max(0, audio.currentTime + getOffset());
      }
    });
  };
  new MutationObserver(attach).observe(document.documentElement, {childList: true, subtree: true});
  document.addEventListener("DOMContentLoaded", attach);
})();
</script>
"""


def _normalize_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def resolve_project_root(project_root: str | Path | None = None) -> Path:
    """Resolve the configured workspace without requiring Colab-specific paths."""
    configured = project_root or os.environ.get("CRICVISION_PROJECT_DIR")
    return Path(configured).expanduser().resolve() if configured else Path(__file__).resolve().parent


def _is_colab_runtime() -> bool:
    return bool(os.environ.get("COLAB_RELEASE_TAG")) or Path("/content").is_dir()


def _video_properties(video_path: str | Path) -> dict[str, int | float]:
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Video file does not exist: {path.name}")
    if path.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv", ".webm"}:
        raise ValueError("Unsupported video format. Use MP4, MOV, AVI, MKV, or WebM.")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open video: {path.name}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        success, _ = capture.read()
        if not success or frame_count < 1 or width < 2 or height < 2:
            raise ValueError(f"Video has no decodable frames: {path.name}")
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Video has no valid frame rate: {path.name}")
        return {
            "frame_count": frame_count,
            "width": width,
            "height": height,
            "fps": fps,
        }
    finally:
        capture.release()


def _read_video_frame(video_path: str | Path | None, frame_index: float) -> np.ndarray | None:
    if not video_path:
        return None
    properties = _video_properties(video_path)
    index = int(frame_index)
    if not 0 <= index < properties["frame_count"]:
        raise ValueError("Selected frame is outside this video's frame range.")
    capture = cv2.VideoCapture(str(video_path))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        success, frame = capture.read()
        if not success:
            raise ValueError(f"Could not decode frame {index}.")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def _frame_preview(video_path: str | Path | None, frame_index: float = 0) -> np.ndarray | None:
    """Return one original-resolution RGB frame for preview and manual selection."""
    try:
        return _read_video_frame(video_path, frame_index)
    except (FileNotFoundError, OSError, TypeError, ValueError, cv2.error):
        return None


def _state_with_analysis_result(
    state: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Add isolated experimental artifacts to the shared active-video state."""
    updated = dict(state)
    for source, target in (
        ("trajectory_csv", "trajectory_path"),
        ("metadata_json", "metadata_path"),
        ("bounce_results", "bounce_path"),
        ("edge_results", "edge_results_path"),
        ("audio_waveform", "audio_waveform_path"),
        ("audio_path", "audio_path"),
        ("annotated_video", "annotated_video"),
        ("output_dir", "output_dir"),
    ):
        value = result.get(source)
        if value is not None:
            updated[target] = str(value)
    updated["analysis_ready"] = bool(updated.get("trajectory_path") and updated.get("metadata_path"))
    updated["analysis_result"] = result
    return updated


def _append_tracking_anchor(
    anchors: dict[str, list[int]],
    frame_index: int,
    point: tuple[float, float],
    *,
    width: int,
    height: int,
) -> dict[str, list[int]]:
    if frame_index < 0:
        raise ValueError("Anchor frame must be non-negative.")
    x, y = point
    if not np.isfinite([x, y]).all():
        raise ValueError("Selected ball coordinates must be finite.")
    pixel = [int(round(x)), int(round(y))]
    if not 0 <= pixel[0] < width or not 0 <= pixel[1] < height:
        raise ValueError("Selected ball point is outside the original video frame.")
    updated = dict(anchors)
    updated[str(frame_index)] = pixel
    return updated


def _selection_point(event: Any) -> tuple[float, float]:
    index = getattr(event, "index", None)
    if not isinstance(index, (list, tuple)) or len(index) < 2:
        raise ValueError("Click a point on the frame to select the ball.")
    return float(index[0]), float(index[1])


def _audio_waveform_figure(
    audio_path: str | Path | None,
    edge_results: dict[str, Any] | None = None,
    cursor_time_sec: float = 0.0,
) -> go.Figure:
    if audio_path is None or not Path(audio_path).is_file():
        return _empty_figure("Audio unavailable for this delivery.")
    from scipy.io import wavfile

    sample_rate, samples = wavfile.read(str(audio_path))
    values = np.asarray(samples)
    if values.ndim == 2:
        values = values.astype(np.float64).mean(axis=1)
    values = values.astype(np.float64)
    if values.size == 0 or sample_rate <= 0:
        return _empty_figure("Audio unavailable for this delivery.")
    peak = float(np.max(np.abs(values)))
    if peak > 0:
        values /= peak
    step = max(1, int(np.ceil(values.size / 6000)))
    offset_value = (edge_results or {}).get("audio_start_relative_to_video_sec")
    try:
        offset = float(offset_value) if offset_value is not None else 0.0
    except (TypeError, ValueError):
        offset = 0.0
    times = np.arange(0, values.size, step, dtype=np.float64) / sample_rate + offset
    figure = go.Figure()
    figure.add_trace(
        go.Scattergl(
            x=times,
            y=values[::step],
            mode="lines",
            name="Audio waveform",
            line={"color": "#22D3EE", "width": 1.2},
        )
    )
    figure.add_shape(
        type="line",
        x0=float(cursor_time_sec),
        x1=float(cursor_time_sec),
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line={"color": "#FF4D67", "width": 2},
    )
    for event in (edge_results or {}).get("spikes", []):
        event_time = event.get("time_sec")
        if event_time is None:
            event_time = float(event.get("audio_time_sec", 0.0)) + offset
        figure.add_vline(
            x=float(event_time),
            line={"color": "#FFB020", "dash": "dash", "width": 1.5},
        )
    figure.update_layout(
        title="Selected video audio · spikes are not proof of contact",
        xaxis_title="Video time (seconds)",
        yaxis_title="Normalized amplitude",
        template="plotly_dark",
        paper_bgcolor="#0D1B2A",
        plot_bgcolor="#0D1B2A",
        height=300,
        margin={"l": 42, "r": 18, "t": 48, "b": 42},
        showlegend=False,
    )
    return figure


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
    tracked_frames = 0
    observed_frames = 0
    for record in deliveries.values():
        try:
            trajectory = pd.read_csv(record["trajectory"])
        except (OSError, ValueError, pd.errors.ParserError):
            continue
        observed_frames += len(trajectory)
        if "visible" in trajectory:
            tracked_frames += int(
                pd.to_numeric(trajectory["visible"], errors="coerce")
                .fillna(0)
                .eq(1)
                .sum()
            )
        recorded_frames = None
        if record["metadata"].is_file():
            try:
                with record["metadata"].open(encoding="utf-8") as file:
                    metadata = json.load(file)
                recorded_frames = metadata.get("total_frames")
            except (OSError, ValueError, TypeError):
                recorded_frames = None
        try:
            total_frames += int(recorded_frames) if recorded_frames is not None else len(trajectory)
        except (TypeError, ValueError):
            total_frames += len(trajectory)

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
    error_source = real_eval if not real_eval.empty else real_comparison
    if error_source.empty or not error_source["ADE"].notna().any():
        error_source = synthetic
    valid_ade = (
        pd.to_numeric(error_source["ADE"], errors="coerce").dropna()
        if not error_source.empty and "ADE" in error_source
        else pd.Series(dtype=np.float64)
    )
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
        "average_ade": float(valid_ade.mean()) if not valid_ade.empty else None,
        "tracking_coverage": (
            tracked_frames / observed_frames if observed_frames else None
        ),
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


def _recent_analysis_history(project_root: Path, limit: int = 6) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    upload_root = project_root / "outputs" / "experimental_uploads"
    if upload_root.is_dir():
        for manifest_path in upload_root.glob("*/analysis_manifest.json"):
            manifest, error = _read_result_json(manifest_path)
            if manifest is None:
                rows.append(
                    {
                        "Analysis": manifest_path.parent.name[:12],
                        "Source": "Video upload",
                        "When": manifest_path.stat().st_mtime,
                        "Status": error or "Manifest unavailable",
                    }
                )
                continue
            source_name = Path(manifest.get("source_video", "Uploaded video")).name
            trajectory = manifest_path.parent / "trajectory.csv"
            status = "Processed"
            if trajectory.is_file():
                try:
                    coverage = _tracking_quality(
                        trajectory,
                        manifest_path.parent / "metadata.json",
                    )["coverage"]
                    status = f"Tracking {coverage:.0%}"
                except (OSError, ValueError):
                    status = "Tracking summary unavailable"
            rows.append(
                {
                    "Analysis": source_name,
                    "Source": "Experimental upload",
                    "When": manifest_path.stat().st_mtime,
                    "Status": status,
                }
            )
    dashboard_root = project_root / "outputs" / "visualizations" / "dashboard"
    if dashboard_root.is_dir():
        for video_path in dashboard_root.glob("delivery_*/**/*.mp4"):
            rows.append(
                {
                    "Analysis": video_path.parent.parent.name.replace("_", " ").title(),
                    "Source": "Reviewed delivery",
                    "When": video_path.stat().st_mtime,
                    "Status": "Prediction exported",
                }
            )
    rows.sort(key=lambda row: row["When"], reverse=True)
    result = pd.DataFrame(rows[:limit], columns=("Analysis", "Source", "When", "Status"))
    if not result.empty:
        result["When"] = pd.to_datetime(result["When"], unit="s").dt.strftime(
            "%Y-%m-%d %H:%M"
        )
    return result


def _readiness_items(project_root: Path, snapshot: dict[str, Any]) -> list[tuple[str, bool, str]]:
    delivery_count = len(snapshot["deliveries"])
    model_count = len(snapshot["models"])
    cv_available = _find_process_video() is not None
    return [
        ("Reviewed deliveries", delivery_count >= len(REVIEWED_DELIVERY_IDS), f"{delivery_count}/5 indexed"),
        ("Model checkpoints", model_count > 0, f"{model_count}/4 available"),
        ("FFmpeg / ffprobe", shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None, "Media tools"),
        ("CV upload pipeline", cv_available, "Automatic / manual initialization"),
        (
            "UltraEdge demo",
            (project_root / "outputs" / "ultraedge" / "edge_results.json").is_file(),
            "Saved example",
        ),
        (
            "Virtual Hot Spot demo",
            (project_root / "outputs" / "virtual_hotspot" / "virtual_hotspot.png").is_file(),
            "RGB simulation",
        ),
    ]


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
        font={"size": 15, "color": "#94A3B8"},
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0D1B2A",
        plot_bgcolor="#0D1B2A",
        height=340,
        margin={"l": 30, "r": 20, "t": 42, "b": 38},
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
        color_discrete_sequence=["#00D4A0", "#22D3EE", "#FF4D67", "#FFB020", "#7C8CF8"],
    )
    figure.update_layout(
        showlegend=False,
        paper_bgcolor="#0D1B2A",
        plot_bgcolor="#0D1B2A",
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
        paper_bgcolor="#0D1B2A",
        plot_bgcolor="#0D1B2A",
        height=360,
        margin={"l": 42, "r": 20, "t": 48, "b": 40},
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
        if settings_path.is_file():
            saved_config, error = _read_result_json(settings_path)
            if error or saved_config != tracking_config:
                raise FileExistsError(
                    "Cached analysis folder contains different tracking settings."
                )
        else:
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

    digest = hashlib.sha256()
    with upload.open("rb") as uploaded_file:
        for block in iter(lambda: uploaded_file.read(1024 * 1024), b""):
            digest.update(block)
    digest.update(
        json.dumps(tracking_config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    analysis_key = digest.hexdigest()
    output_dir = (
        project_root / "outputs" / "experimental_uploads" / analysis_key[:24]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "analysis_manifest.json"
    if manifest_path.is_file():
        with manifest_path.open(encoding="utf-8") as manifest_file:
            manifest = json.load(manifest_file)
        if manifest.get("analysis_key") != analysis_key:
            raise ValueError("Cached upload manifest does not match the selected video.")
        source_video = Path(manifest["source_video"])
        processing_result = manifest["processor_result"]
    else:
        source_video = output_dir / f"input{upload.suffix.lower() or '.mp4'}"
        if not source_video.is_file():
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
        manifest_path.write_text(
            json.dumps(
                {
                    "analysis_key": analysis_key,
                    "source_video": str(source_video),
                    "processor_result": processing_result,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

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
        "output_dir": str(output_dir),
        "annotated_video": str(cv_preview) if cv_preview else None,
        "download_file": str(cv_preview) if cv_preview else None,
        "trajectory_csv": str(trajectory_path) if trajectory_path else None,
        "metadata_json": str(metadata_path) if metadata_path else None,
        "bounce_results": _resolve_result_path(
            processing_result.get("bounce_results"),
            output_dir,
        ),
        "edge_results": _resolve_result_path(
            processing_result.get("edge_results"),
            output_dir,
        ),
        "audio_waveform": _resolve_result_path(
            processing_result.get("audio_waveform"),
            output_dir,
        ),
        "audio_path": _resolve_result_path(
            processing_result.get("audio_path"),
            output_dir,
        ),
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


def _reviewed_active_state(
    project_root: Path,
    delivery_id: int | None,
    deliveries: dict[int, dict[str, Path]],
) -> dict[str, Any]:
    if delivery_id is None or delivery_id not in deliveries:
        return {
            "mode": REVIEWED_MODE,
            "delivery_id": None,
            "video_path": None,
            "trajectory_path": None,
            "metadata_path": None,
            "bounce_path": None,
            "output_dir": None,
            "analysis_ready": False,
            "analysis_result": None,
            "selected_frame": 0,
        }
    record = deliveries[delivery_id]
    source_video = _video_for_delivery(project_root, delivery_id)
    return {
        "mode": REVIEWED_MODE,
        "delivery_id": delivery_id,
        "video_path": str(source_video),
        "trajectory_path": str(record["trajectory"]),
        "metadata_path": str(record["metadata"]),
        "bounce_path": str(record["bounce"]),
        "output_dir": str(record["directory"]),
        "analysis_ready": record["trajectory"].is_file(),
        "analysis_result": None,
        "selected_frame": 0,
    }


def _upload_active_state(video_path: str | Path | None) -> dict[str, Any]:
    if not video_path:
        return {
            "mode": EXPERIMENTAL_MODE,
            "delivery_id": None,
            "video_path": None,
            "trajectory_path": None,
            "metadata_path": None,
            "bounce_path": None,
            "edge_results_path": None,
            "audio_path": None,
            "audio_waveform_path": None,
            "annotated_video": None,
            "output_dir": None,
            "analysis_ready": False,
            "analysis_result": None,
            "selected_frame": 0,
        }
    return {
        **_upload_active_state(None),
        "video_path": str(Path(video_path).expanduser().resolve()),
    }


def _active_delivery_record(state: dict[str, Any]) -> tuple[int, dict[str, Path]]:
    delivery_id = int(state.get("delivery_id") or 1)
    trajectory = state.get("trajectory_path")
    metadata = state.get("metadata_path")
    if not trajectory or not metadata:
        raise FileNotFoundError("Analyze the active video before requesting predictions.")
    trajectory_path = Path(trajectory)
    metadata_path = Path(metadata)
    if not trajectory_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError("The active video has no completed trajectory analysis.")
    bounce_value = state.get("bounce_path")
    bounce_path = Path(bounce_value) if bounce_value else trajectory_path.parent / "bounce_results.json"
    return delivery_id, {
        "trajectory": trajectory_path,
        "metadata": metadata_path,
        "bounce": bounce_path,
        "directory": Path(state.get("output_dir") or trajectory_path.parent),
    }


def _active_frame_range(state: dict[str, Any]) -> tuple[int, int]:
    video_path = state.get("video_path")
    if video_path and Path(video_path).is_file():
        maximum = max(int(_video_properties(video_path)["frame_count"]) - 1, 0)
        selected = int(state.get("selected_frame", 0))
        return maximum, min(max(selected, 0), maximum)
    try:
        _, record = _active_delivery_record(state)
        maximum, _ = _preferred_delivery_frame({"trajectory": record["trajectory"]})
        return maximum, 0
    except (FileNotFoundError, KeyError, OSError, ValueError, pd.errors.ParserError):
        return 1, 0


def _active_context_text(state: dict[str, Any]) -> str:
    video_path = state.get("video_path")
    if not video_path:
        return "**Active video:** none selected · choose a reviewed delivery or upload a clip in Match Analysis."
    mode = "Reviewed" if state.get("mode") == REVIEWED_MODE else "Experimental upload"
    delivery = (
        f"Delivery {int(state['delivery_id']):02d}"
        if state.get("delivery_id") is not None and state.get("mode") == REVIEWED_MODE
        else Path(video_path).name
    )
    readiness = "analysis ready" if state.get("analysis_ready") else "video selected · analysis pending"
    selected_frame = state.get("selected_frame")
    frame_text = (
        f" · selected frame {int(selected_frame)}"
        if isinstance(selected_frame, (int, float))
        else ""
    )
    return f"**Active video:** {mode} · {delivery} · {readiness}{frame_text}"


def _ranked_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame(columns=["Rank", "Model", *METRICS])
    columns = [column for column in METRICS if column in metrics]
    if not columns:
        return pd.DataFrame(columns=["Rank", "Model", *METRICS])
    ranked = metrics.groupby("model", as_index=False)[columns].mean(numeric_only=True)
    sort_column = "ADE" if "ADE" in ranked else columns[0]
    ranked = ranked.sort_values(sort_column, na_position="last").reset_index(drop=True)
    ranked.insert(0, "Rank", np.arange(1, len(ranked) + 1))
    ranked = ranked.rename(columns={"model": "Model"})
    return ranked[["Rank", "Model", *columns]]


def _plot_trajectory_analytics(
    forecast: dict[str, Any],
    bounce_point: tuple[float, float] | None,
    bounce_frame: int | None,
) -> tuple[go.Figure, go.Figure, go.Figure, go.Figure]:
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
                x=np.where(input_mask, observed[:, 0], np.nan),
                y=np.where(input_mask, observed[:, 1], np.nan),
                mode="lines+markers",
                name="Observed",
                connectgaps=False,
                line={"color": "#00D4A0", "width": 3},
            )
        )
    if actual_mask.any():
        xy.add_trace(
            go.Scatter(
                x=np.where(actual_mask, actual[:, 0], np.nan),
                y=np.where(actual_mask, actual[:, 1], np.nan),
                mode="lines+markers",
                name="Actual future",
                connectgaps=False,
                line={"color": "#22D3EE", "width": 3},
            )
        )
    xy.add_trace(
        go.Scatter(
            x=predicted[:, 0],
            y=predicted[:, 1],
            mode="lines+markers",
            name="Predicted future",
            line={"color": "#FF4D67", "width": 3, "dash": "dash"},
        )
    )
    if bounce_point is not None and bounce_frame is not None and origin >= bounce_frame:
        xy.add_trace(
            go.Scatter(
                x=[bounce_point[0]],
                y=[bounce_point[1]],
                mode="markers",
                name="Estimated bounce",
                marker={"color": "#FFB020", "size": 13, "symbol": "x"},
            )
        )
    xy.update_layout(
        title=f"Trajectory at origin frame {origin}",
        xaxis_title="X (pixels)",
        yaxis_title="Y (pixels)",
        yaxis={"autorange": "reversed"},
        template="plotly_dark",
        paper_bgcolor="#0D1B2A",
        plot_bgcolor="#0D1B2A",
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
                    x=input_frames,
                    y=np.where(input_mask, observed[:, coordinate_index], np.nan),
                    mode="lines+markers",
                    name="Observed",
                    connectgaps=False,
                    line={"color": "#00D4A0", "width": 2},
                )
            )
        if actual_mask.any():
            chart.add_trace(
                go.Scatter(
                    x=future_frames,
                    y=np.where(actual_mask, actual[:, coordinate_index], np.nan),
                    mode="lines+markers",
                    name="Actual future",
                    connectgaps=False,
                    line={"color": "#22D3EE", "width": 2},
                )
            )
        chart.add_trace(
            go.Scatter(
                x=future_frames,
                y=predicted[:, coordinate_index],
                mode="lines+markers",
                name="Predicted future",
                line={"color": "#FF4D67", "width": 2, "dash": "dash"},
            )
        )
        chart.update_layout(
            title=f"{axis_name} coordinate by frame",
            xaxis_title="Frame",
            yaxis_title=f"{axis_name} (pixels)",
            template="plotly_dark",
            paper_bgcolor="#0D1B2A",
            plot_bgcolor="#0D1B2A",
        )

    error_chart = go.Figure()
    if actual_mask.any():
        pixel_errors = np.linalg.norm(actual - predicted, axis=1)
        error_chart.add_trace(
            go.Scatter(
                x=future_frames[actual_mask],
                y=pixel_errors[actual_mask],
                mode="lines+markers",
                name="Prediction error",
                line={"color": "#FFB020", "width": 2},
            )
        )
    error_chart.update_layout(
        title="Prediction error by future frame",
        xaxis_title="Frame",
        yaxis_title="Euclidean error (pixels)",
        template="plotly_dark",
        paper_bgcolor="#0D1B2A",
        plot_bgcolor="#0D1B2A",
    )
    return xy, x_chart, y_chart, error_chart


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
    *,
    folder: Path | None = None,
) -> tuple[Any, Any, Any, Any, str, str]:
    media = media or MediaCache(project_root)
    folder = folder or project_root / "outputs" / "ultraedge"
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
    if result is not None and isinstance(result.get("spikes"), list):
        events = [
            event for event in result["spikes"]
            if isinstance(event, dict)
        ]
        result = dict(result)
        result.setdefault("audio_spike_detected", bool(events))
        if events:
            event = events[0]
            result.setdefault(
                "audio_spike_time_sec",
                event.get("time_sec", event.get("audio_time_sec")),
            )
            result.setdefault("audio_spike_frame", event.get("frame"))
        result.setdefault("synchronization_verified", False)
        result.setdefault("contact_status", "Inconclusive audio spike analysis")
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


def _active_video_output_dir(project_root: Path, video_path: str | Path) -> Path:
    """Create stable, isolated output storage keyed by the selected video bytes."""
    digest = hashlib.sha256()
    with Path(video_path).open("rb") as video_file:
        for block in iter(lambda: video_file.read(1024 * 1024), b""):
            digest.update(block)
    return project_root / "outputs" / "active_video_demos" / digest.hexdigest()[:24]


def _edge_event_figure(result: dict[str, Any] | None) -> go.Figure:
    figure = go.Figure()
    events = result.get("spikes", []) if result else []
    usable = [
        event for event in events
        if isinstance(event, dict)
        and isinstance(event.get("audio_time_sec"), (int, float))
        and np.isfinite(event["audio_time_sec"])
    ]
    if usable:
        figure.add_trace(
            go.Scatter(
                x=[event["audio_time_sec"] for event in usable],
                y=[event.get("rms") for event in usable],
                mode="markers",
                name="Detected audio spikes",
                marker={"color": "#FFB020", "size": 11},
                text=[f"Frame: {event.get('frame', 'unavailable')}" for event in usable],
                hovertemplate="%{text}<br>Audio time: %{x:.3f}s<extra></extra>",
            )
        )
    else:
        figure.add_annotation(
            text="No audio spike events are available",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={"color": "#94A3B8"},
        )
    figure.update_layout(
        title="Experimental audio-spike events — not confirmed contact",
        xaxis_title="Audio time (seconds)",
        yaxis_title="RMS peak amplitude",
        template="plotly_dark",
        paper_bgcolor="#0D1B2A",
        plot_bgcolor="#0D1B2A",
        shapes=[
            {
                "type": "line",
                "x0": 0,
                "x1": 0,
                "y0": 0,
                "y1": 1,
                "yref": "paper",
                "line": {"color": "#22D3EE", "width": 2, "dash": "dot"},
            }
        ],
    )
    return figure


def _audio_sync_offset_html(result: dict[str, Any] | None) -> str:
    raw_offset = result.get("audio_start_relative_to_video_sec") if result else None
    try:
        offset = float(raw_offset)
    except (TypeError, ValueError):
        offset = 0.0
    if not np.isfinite(offset):
        offset = 0.0
    return (
        '<span id="active-media-sync-offset" '
        f'data-offset="{offset:.6f}"></span>'
    )


def _analyze_active_video_audio(
    project_root: Path,
    state: dict[str, Any],
    media: MediaCache,
) -> tuple[Any, Any, go.Figure, Any, str, str, dict[str, Any]]:
    video_path = state.get("video_path")
    if not video_path or not Path(video_path).is_file():
        raise FileNotFoundError("Select an active video in Match Analysis first.")
    properties = _video_properties(video_path)
    output_dir = _active_video_output_dir(project_root, video_path) / "ultraedge"
    output_dir.mkdir(parents=True, exist_ok=True)
    from src.computer_vision.edge_detection import analyze

    frame_times = np.arange(int(properties["frame_count"]), dtype=np.float64) / float(
        properties["fps"]
    )
    analyze(Path(video_path), output_dir, frame_times, 0.0)
    audio, waveform, spikes, result, status, timing = _ultraedge_view(
        project_root,
        media,
        folder=output_dir,
    )
    if result is None and not (output_dir / "original_audio.wav").is_file():
        status += "\nNo audio stream was detected in the active video."
    status += (
        "\n\nAnalysis uses signal-processing thresholds only; audio spikes do not "
        "establish ball contact."
    )
    updated_state = dict(state)
    updated_state["edge_results_path"] = (
        str(output_dir / "edge_results.json")
        if (output_dir / "edge_results.json").is_file()
        else None
    )
    updated_state["audio_path"] = str(output_dir / "original_audio.wav") if audio else None
    updated_state["audio_waveform_path"] = (
        str(output_dir / "audio_waveform.png") if waveform else None
    )
    return audio, waveform, _edge_event_figure(result), result, status, timing, updated_state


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
        highlighted if highlighted.is_file() and not used_combined_fallback else None,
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
    if staged_highlighted is not None:
        status_parts.append("Separate highlighted image available.")
    elif used_combined_fallback:
        status_parts.append(
            "The combined comparison contains the highlighted view and is displayed once."
        )
    else:
        status_parts.append("virtual_hotspot.png not found.")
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
    initial_delivery = (
        reviewed_delivery_choices[0][1]
        if reviewed_delivery_choices
        else delivery_choices[0][1]
        if delivery_choices
        else None
    )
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
    initial_active_state = (
        _reviewed_active_state(
            root,
            _delivery_id_from_choice(initial_reviewed_delivery),
            reviewed_deliveries,
        )
        if initial_reviewed_delivery
        else _upload_active_state(None)
    )

    with gr.Blocks(title="CricVision AI") as app:
        gr.HTML(
            '<div class="cric-header"><svg class="cric-mark" viewBox="0 0 48 48" '
            'aria-hidden="true"><circle cx="24" cy="24" r="20" fill="#00D4A0"/>'
            '<path d="M12 30c8-1 16-9 18-17M17 37c8-1 16-9 18-17" '
            'fill="none" stroke="#07111F" stroke-width="2.5" stroke-linecap="round"/>'
            '<circle cx="30" cy="16" r="4" fill="#22D3EE"/></svg>'
            '<div class="cric-brand"><h1>CricVision AI</h1>'
            "<p>Intelligent Cricket Analytics and DRS Simulation</p></div></div>"
        )
        active_video_state = gr.State(initial_active_state)
        active_context = gr.Markdown(
            value=_active_context_text(initial_active_state),
            elem_classes=["active-context"],
        )
        active_sync_offset = gr.HTML(
            '<span id="active-media-sync-offset" data-offset="0"></span>'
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
                    gr.Number(
                        value=(
                            round(snapshot["average_ade"], 2)
                            if snapshot["average_ade"] is not None
                            else None
                        ),
                        label="Mean ADE (px)",
                        interactive=False,
                        elem_classes=["metric-card"],
                    )
                    gr.Number(
                        value=(
                            round(snapshot["tracking_coverage"] * 100, 1)
                            if snapshot["tracking_coverage"] is not None
                            else None
                        ),
                        label="Reviewed visibility (%)",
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
                with gr.Row():
                    gr.Dataframe(
                        value=_ranked_metrics(real_source),
                        label="Model leaderboard — lower ADE is better",
                        interactive=False,
                    )
                    gr.Dataframe(
                        value=pd.DataFrame(
                            _readiness_items(root, snapshot),
                            columns=("System", "Ready", "Details"),
                        ),
                        label="Local runtime readiness",
                        interactive=False,
                    )
                gr.Dataframe(
                    value=_recent_analysis_history(root),
                    label="Recent analysis history",
                    interactive=False,
                )

            with gr.Tab("Match Analysis"):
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
                with gr.Accordion(
                    "Frame selection and semi-automatic ball anchors",
                    open=False,
                ):
                    analysis_frame = gr.Slider(
                        minimum=0,
                        maximum=_max_delivery_frame(deliveries),
                        value=0,
                        step=1,
                        label="Selected video frame",
                    )
                    frame_preview = gr.Image(
                        label="Click the ball to add an anchor",
                        type="numpy",
                        interactive=False,
                        elem_id="manual-ball-anchor-frame",
                    )
                    anchor_state = gr.State({})
                    anchor_status = gr.Markdown(
                        "Semi-automatic initialization uses manually selected "
                        "original-pixel ball points on consecutive frames."
                    )
                    clear_anchors = gr.Button("Clear manual anchors", variant="secondary")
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
                    original_video = gr.Video(
                        label="Original video",
                        elem_id="active-video-sync",
                    )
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

                def active_source_for_controls(
                    mode: str,
                    delivery_choice: str | None,
                    upload_path: str | None,
                ) -> Path | None:
                    if mode == EXPERIMENTAL_MODE:
                        return Path(upload_path) if upload_path else None
                    delivery_id = _delivery_id_from_choice(delivery_choice)
                    if delivery_id not in reviewed_deliveries:
                        return None
                    return _video_for_delivery(root, delivery_id)

                def update_reviewed_active(delivery_choice: str | None):
                    delivery_id = _delivery_id_from_choice(delivery_choice)
                    state = _reviewed_active_state(
                        root,
                        delivery_id,
                        reviewed_deliveries,
                    )
                    maximum, _ = _active_frame_range(state)
                    preview = _frame_preview(state.get("video_path"), 0)
                    staged_video = (
                        media_cache.video(state["video_path"])
                        if state.get("video_path") and Path(state["video_path"]).is_file()
                        else None
                    )
                    return (
                        state,
                        _active_context_text(state),
                        gr.update(minimum=0, maximum=max(maximum, 1), value=0, step=1),
                        preview,
                        {},
                        "",
                        "Manual anchors cleared. Select the ball in two consecutive frames.",
                        str(staged_video) if staged_video else None,
                        _video_fallback_html(staged_video, None),
                    )

                def update_upload_active(upload_path: str | None):
                    state = _upload_active_state(upload_path)
                    try:
                        maximum = int(_video_properties(upload_path)["frame_count"]) - 1 if upload_path else 1
                    except (FileNotFoundError, OSError, TypeError, ValueError):
                        maximum = 1
                    preview = _frame_preview(upload_path, 0)
                    try:
                        staged_video = media_cache.video(upload_path)
                    except (FileNotFoundError, MediaError, OSError):
                        staged_video = None
                    return (
                        state,
                        _active_context_text(state),
                        gr.update(minimum=0, maximum=max(maximum, 1), value=0, step=1),
                        preview,
                        {},
                        "",
                        "Upload selected. Select the ball in two consecutive frames.",
                        str(staged_video) if staged_video else None,
                        _video_fallback_html(staged_video, None),
                    )

                def update_frame_preview(
                    mode: str,
                    delivery_choice: str | None,
                    upload_path: str | None,
                    frame_index: float,
                    state: dict[str, Any],
                ):
                    source = active_source_for_controls(mode, delivery_choice, upload_path)
                    updated_state = dict(state)
                    updated_state["selected_frame"] = int(frame_index)
                    return (
                        _frame_preview(source, frame_index),
                        updated_state,
                        _active_context_text(updated_state),
                    )

                def add_manual_anchor(
                    mode: str,
                    delivery_choice: str | None,
                    upload_path: str | None,
                    frame_index: float,
                    anchors: dict[str, list[int]] | None,
                    event: gr.SelectData,
                ):
                    source = active_source_for_controls(mode, delivery_choice, upload_path)
                    if source is None or not source.is_file():
                        return anchors or {}, "", "Select or upload a valid video first."
                    try:
                        properties = _video_properties(source)
                        point = _selection_point(event)
                        updated = _append_tracking_anchor(
                            anchors or {},
                            int(frame_index),
                            point,
                            width=int(properties["width"]),
                            height=int(properties["height"]),
                        )
                    except (OSError, TypeError, ValueError) as error:
                        return anchors or {}, "", f"Could not add anchor: {error}"
                    settings = json.dumps(
                        {"color": "auto", "anchors": updated},
                        indent=2,
                    )
                    frames = ", ".join(sorted(updated, key=int))
                    return (
                        updated,
                        settings,
                        f"Added ball anchor at frame {int(frame_index)}. "
                        f"Selected anchor frames: {frames}. The CV pipeline will "
                        "validate that at least two are consecutive.",
                    )

                reviewed_delivery.input(
                    update_reviewed_active,
                    inputs=[reviewed_delivery],
                    outputs=[
                        active_video_state,
                        active_context,
                        analysis_frame,
                        frame_preview,
                        anchor_state,
                        tracking_config,
                        anchor_status,
                        original_video,
                        video_inline_fallback,
                    ],
                )
                app.load(
                    update_reviewed_active,
                    inputs=[reviewed_delivery],
                    outputs=[
                        active_video_state,
                        active_context,
                        analysis_frame,
                        frame_preview,
                        anchor_state,
                        tracking_config,
                        anchor_status,
                        original_video,
                        video_inline_fallback,
                    ],
                )
                upload_input.change(
                    update_upload_active,
                    inputs=[upload_input],
                    outputs=[
                        active_video_state,
                        active_context,
                        analysis_frame,
                        frame_preview,
                        anchor_state,
                        tracking_config,
                        anchor_status,
                        original_video,
                        video_inline_fallback,
                    ],
                )
                analysis_frame.change(
                    update_frame_preview,
                    inputs=[
                        analysis_mode,
                        reviewed_delivery,
                        upload_input,
                        analysis_frame,
                        active_video_state,
                    ],
                    outputs=[frame_preview, active_video_state, active_context],
                )
                frame_preview.select(
                    add_manual_anchor,
                    inputs=[
                        analysis_mode,
                        reviewed_delivery,
                        upload_input,
                        analysis_frame,
                        anchor_state,
                    ],
                    outputs=[anchor_state, tracking_config, anchor_status],
                )
                clear_anchors.click(
                    lambda: ({}, "", "Manual anchors cleared."),
                    outputs=[anchor_state, tracking_config, anchor_status],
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
                                active_state = _upload_active_state(upload_path)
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
                                    active_state,
                                    _active_context_text(active_state),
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
                            active_state = _state_with_analysis_result(
                                _upload_active_state(result["source_video"]),
                                result,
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
                                active_state,
                                _active_context_text(active_state),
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
                        active_state = _reviewed_active_state(
                            root,
                            delivery_id,
                            reviewed_deliveries,
                        )
                        active_state["analysis_ready"] = True
                        active_state["annotated_video"] = str(artifacts["annotated_video"])
                        active_state["analysis_result"] = {
                            "model": model_name,
                            "origin_frame": artifacts["origin_frame"],
                            "prediction_error_px": forecast["prediction_error_px"],
                        }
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
                            active_state,
                            _active_context_text(active_state),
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
                        if mode == EXPERIMENTAL_MODE:
                            active_state = _upload_active_state(upload_path)
                        else:
                            active_state = _reviewed_active_state(
                                root,
                                _delivery_id_from_choice(delivery_choice),
                                reviewed_deliveries,
                            )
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
                            active_state,
                            _active_context_text(active_state),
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
                        active_video_state,
                        active_context,
                    ],
                )

            with gr.Tab("AI Laboratory"):
                with gr.Tabs():
                    with gr.Tab("Model Performance"):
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
                                choices=reviewed_delivery_choices,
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
                        with gr.Row():
                            trajectory_plot = gr.Plot(label="Actual versus predicted trajectory")
                            x_plot = gr.Plot(label="X coordinate")
                        with gr.Row():
                            y_plot = gr.Plot(label="Y coordinate")
                            error_plot = gr.Plot(label="Prediction error by frame")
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
                                xy, x_chart, y_chart, error_chart = _plot_trajectory_analytics(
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
                                    error_chart,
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
                                return f"**Analytics unavailable:** {error}", blank, blank, blank, blank, None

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
                                error_plot,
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
                                error_plot,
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
                                error_plot,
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
                                error_plot,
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
                                error_plot,
                                attention_image,
                            ],
                        )

            with gr.Tab("Hawk-Eye Simulation"):
                gr.Markdown("## Interactive 3D trajectory and replay")
                gr.Markdown(
                    "Depth is illustrative and not calibrated from camera geometry. "
                    "Choose **Replay** in the Plotly chart to animate the observed and predicted path."
                )
                simulation_models = [*model_choices, "Baseline"]
                with gr.Row():
                    simulation_delivery = gr.Dropdown(
                        choices=reviewed_delivery_choices,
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
                        value=(
                            _preferred_delivery_frame(deliveries[
                                _delivery_id_from_choice(initial_delivery)
                            ])[1]
                            if initial_delivery
                            and _delivery_id_from_choice(initial_delivery) in deliveries
                            else 0
                        ),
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
                    maximum, preferred = _preferred_delivery_frame(deliveries[delivery_id])
                    return gr.update(
                        minimum=0,
                        maximum=max(maximum, 1),
                        value=preferred,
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


            with gr.Tab("UltraEdge"):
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
                        elem_id="saved-ultraedge-audio",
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
                gr.Markdown("### Active video audio analysis")
                gr.Markdown(
                    "Runs signal-processing spike analysis on the video selected in "
                    "Match Analysis. Results are saved under an isolated "
                    "`outputs/active_video_demos/` folder and never overwrite the "
                    "separate saved demonstration."
                )
                active_audio_button = gr.Button(
                    "Analyze active video audio",
                    variant="secondary",
                )
                with gr.Row():
                    active_audio = gr.Audio(
                        type="filepath",
                        label="Active-video audio",
                        interactive=False,
                        elem_id="active-audio-sync",
                    )
                    active_waveform = gr.Image(
                        type="pil",
                        label="Active-video waveform",
                    )
                active_spike_plot = gr.Plot(
                    label="Active-video spike events",
                    value=_edge_event_figure(None),
                    elem_id="active-audio-waveform",
                )
                active_audio_status = gr.Markdown()
                active_audio_timing = gr.Markdown()
                active_audio_results = gr.JSON(
                    label="Active-video audio analysis (not contact confirmation)",
                )

                def analyze_active_audio(state: dict[str, Any]):
                    try:
                        audio, waveform, spikes, result, status, timing, updated_state = (
                            _analyze_active_video_audio(root, state, media_cache)
                        )
                        return (
                            audio,
                            waveform,
                            spikes,
                            result,
                            status,
                            timing,
                            updated_state,
                            _active_context_text(updated_state),
                            _audio_sync_offset_html(result),
                        )
                    except (
                        FileNotFoundError,
                        ImportError,
                        OSError,
                        RuntimeError,
                        TypeError,
                        ValueError,
                    ) as error:
                        return (
                            None,
                            None,
                            _empty_figure(str(error)),
                            None,
                            f"**Active-video audio analysis unavailable:** {error}",
                            "Audio-visual synchronization remains unverified.",
                            state,
                            _active_context_text(state),
                            _audio_sync_offset_html(None),
                        )

                active_audio_button.click(
                    analyze_active_audio,
                    inputs=[active_video_state],
                    outputs=[
                        active_audio,
                        active_waveform,
                        active_spike_plot,
                        active_audio_results,
                        active_audio_status,
                        active_audio_timing,
                        active_video_state,
                        active_context,
                        active_sync_offset,
                    ],
                )


            with gr.Tab("Virtual Hot Spot"):
                hotspot_initial = _hotspot_view(root, media_cache)
                hotspot_mode = gr.Radio(
                    choices=[
                        "Saved separate-match demonstration",
                        "Manual RGB simulation on active video",
                    ],
                    value="Saved separate-match demonstration",
                    label="Virtual Hot Spot mode",
                )
                with gr.Column() as saved_hotspot_panel:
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
                with gr.Column(visible=False) as active_hotspot_panel:
                    gr.Markdown("## Manual RGB simulation — active video")
                    gr.Markdown(
                        "Select a frame, then click the region to illustrate. Optional "
                        "optical flow follows the point where consistent. This is not "
                        "thermal imaging, automated contact detection, or proof of impact."
                    )
                    active_hotspot_frame = gr.Slider(
                        minimum=0,
                        maximum=1,
                        value=0,
                        step=1,
                        label="Active-video reference frame",
                    )
                    active_hotspot_preview = gr.Image(
                        label="Click to choose an illustrative region",
                        type="numpy",
                        interactive=False,
                        elem_id="manual-hotspot-frame",
                    )
                    hotspot_point_state = gr.State(None)
                    hotspot_point_status = gr.Markdown(
                        "Choose an active video in Match Analysis, then select a point."
                    )
                    with gr.Row():
                        hotspot_radius = gr.Slider(
                            minimum=4,
                            maximum=60,
                            value=18,
                            step=1,
                            label="Highlight radius (pixels)",
                        )
                        hotspot_intensity = gr.Slider(
                            minimum=0.1,
                            maximum=1.0,
                            value=0.8,
                            step=0.05,
                            label="Illustrative highlight intensity",
                        )
                        hotspot_slow_motion = gr.Slider(
                            minimum=1,
                            maximum=8,
                            value=5,
                            step=0.5,
                            label="Replay slow motion (×)",
                        )
                    hotspot_generate = gr.Button(
                        "Generate manual replay",
                        variant="primary",
                    )
                    active_hotspot_video = gr.Video(
                        label="Manual RGB simulation replay",
                    )
                    active_hotspot_status = gr.Markdown()
                    active_hotspot_results = gr.JSON(
                        label="Simulation metadata and limitations",
                    )

                def set_hotspot_mode(mode: str):
                    active = mode == "Manual RGB simulation on active video"
                    return gr.update(visible=not active), gr.update(visible=active)

                hotspot_mode.change(
                    set_hotspot_mode,
                    inputs=[hotspot_mode],
                    outputs=[saved_hotspot_panel, active_hotspot_panel],
                )

                def update_hotspot_preview(state: dict[str, Any]):
                    maximum, preferred = _active_frame_range(state)
                    frame_index = int(state.get("selected_frame", preferred))
                    frame_index = min(max(frame_index, 0), maximum)
                    return (
                        gr.update(
                            minimum=0,
                            maximum=max(maximum, 1),
                            value=frame_index,
                            step=1,
                        ),
                        _frame_preview(state.get("video_path"), frame_index),
                        None,
                        "Select an active video frame and click the illustrative region.",
                    )

                active_video_state.change(
                    update_hotspot_preview,
                    inputs=[active_video_state],
                    outputs=[
                        active_hotspot_frame,
                        active_hotspot_preview,
                        hotspot_point_state,
                        hotspot_point_status,
                    ],
                )

                def update_hotspot_frame(frame_index: float, state: dict[str, Any]):
                    updated_state = dict(state)
                    updated_state["selected_frame"] = int(frame_index)
                    return (
                        _frame_preview(state.get("video_path"), frame_index),
                        None,
                        "Frame updated. Click the region to illustrate.",
                        updated_state,
                        _active_context_text(updated_state),
                    )

                active_hotspot_frame.change(
                    update_hotspot_frame,
                    inputs=[active_hotspot_frame, active_video_state],
                    outputs=[
                        active_hotspot_preview,
                        hotspot_point_state,
                        hotspot_point_status,
                        active_video_state,
                        active_context,
                    ],
                )

                def choose_hotspot_point(
                    state: dict[str, Any],
                    frame_index: float,
                    event: gr.SelectData,
                ):
                    video_path = state.get("video_path")
                    if not video_path or not Path(video_path).is_file():
                        return None, "Select an active video in Match Analysis first."
                    try:
                        point = _selection_point(event)
                        properties = _video_properties(video_path)
                        x, y = int(round(point[0])), int(round(point[1]))
                        if not 0 <= x < properties["width"] or not 0 <= y < properties["height"]:
                            raise ValueError("Selected point falls outside the video frame.")
                    except (OSError, TypeError, ValueError) as error:
                        return None, f"Could not select the region: {error}"
                    selection = {"frame": int(frame_index), "x": x, "y": y}
                    return (
                        selection,
                        f"Manual region selected at frame {int(frame_index)}, "
                        f"({x}, {y}) original pixels.",
                    )

                active_hotspot_preview.select(
                    choose_hotspot_point,
                    inputs=[active_video_state, active_hotspot_frame],
                    outputs=[hotspot_point_state, hotspot_point_status],
                )

                def generate_hotspot_replay(
                    state: dict[str, Any],
                    selection: dict[str, int] | None,
                    radius: float,
                    intensity: float,
                    slow_factor: float,
                ):
                    try:
                        video_path = state.get("video_path")
                        if not video_path or not Path(video_path).is_file():
                            raise FileNotFoundError(
                                "Select an active video in Match Analysis first."
                            )
                        if selection is None:
                            raise ValueError("Click an illustrative point in the frame first.")
                        from src.computer_vision.virtual_hotspot import export_manual_replay

                        output_dir = _active_video_output_dir(root, video_path) / "virtual_hotspot"
                        result = export_manual_replay(
                            video_path,
                            output_dir,
                            selection,
                            radius=int(radius),
                            intensity=float(intensity),
                            slow_motion_factor=float(slow_factor),
                        )
                        result_file = Path(str(result["results"]))
                        details, _ = _read_result_json(result_file)
                        staged_video = media_cache.video(result["video"])
                        return (
                            str(staged_video) if staged_video else None,
                            "Manual RGB Gaussian illustration exported. "
                            "Optical-flow tracking is approximate; contact is not confirmed.",
                            details,
                        )
                    except (
                        FileNotFoundError,
                        ImportError,
                        OSError,
                        RuntimeError,
                        TypeError,
                        ValueError,
                    ) as error:
                        return None, f"**Simulation unavailable:** {error}", None

                hotspot_generate.click(
                    generate_hotspot_replay,
                    inputs=[
                        active_video_state,
                        hotspot_point_state,
                        hotspot_radius,
                        hotspot_intensity,
                        hotspot_slow_motion,
                    ],
                    outputs=[
                        active_hotspot_video,
                        active_hotspot_status,
                        active_hotspot_results,
                    ],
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

        def sync_active_delivery(state: dict[str, Any]):
            context = _active_context_text(state)
            delivery_id = state.get("delivery_id")
            if (
                state.get("mode") == REVIEWED_MODE
                and delivery_id in deliveries
            ):
                choice = f"delivery_{int(delivery_id):02d}"
                return (
                    context,
                    gr.update(value=choice),
                    gr.update(value=choice),
                    gr.update(value=choice),
                )
            return context, gr.update(), gr.update(), gr.update()

        def state_from_delivery_choice(delivery_choice: str | None):
            delivery_id = _delivery_id_from_choice(delivery_choice)
            return _reviewed_active_state(root, delivery_id, reviewed_deliveries)

        active_video_state.change(
            sync_active_delivery,
            inputs=[active_video_state],
            outputs=[
                active_context,
                reviewed_delivery,
                analytics_delivery,
                simulation_delivery,
            ],
        )
        analytics_delivery.input(
            state_from_delivery_choice,
            inputs=[analytics_delivery],
            outputs=[active_video_state],
        )
        simulation_delivery.input(
            state_from_delivery_choice,
            inputs=[simulation_delivery],
            outputs=[active_video_state],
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
        head=MEDIA_SYNC_HEAD,
        css=NORMALIZE_CSS,
    )


if __name__ == "__main__":
    launch_dashboard(prevent_thread_lock=False, open_browser=True)
