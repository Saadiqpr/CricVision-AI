"""Dashboard initialization and saved-result discovery tests."""

import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from app import (
    _best_model,
    _hotspot_view,
    _project_snapshot,
    _run_video_processor,
    _selected_forecast,
    _ultraedge_view,
    build_dashboard,
    standardize_metrics,
)


class DashboardTests(unittest.TestCase):
    def test_dashboard_initializes_without_project_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            dashboard = build_dashboard(temporary_directory)

            self.assertIsInstance(dashboard, gr.Blocks)
            tabs = [
                component.get("props", {}).get("label")
                for component in dashboard.config.get("components", [])
                if component.get("type") == "tabitem"
            ]
            self.assertEqual(
                tabs,
                [
                    "Dashboard",
                    "Video Analysis",
                    "Model Comparison",
                    "Trajectory Analytics",
                    "DRS Simulation",
                ],
            )

    def test_dashboard_uses_saved_delivery_model_and_real_metrics(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            delivery = root / "outputs" / "delivery_02"
            model_dir = root / "outputs" / "trained_models"
            graph_dir = root / "outputs" / "graphs"
            delivery.mkdir(parents=True)
            model_dir.mkdir(parents=True)
            graph_dir.mkdir(parents=True)
            pd.DataFrame(
                [
                    {"delivery_id": 2, "frame": 0, "x": 1, "y": 2, "visible": 1},
                    {"delivery_id": 2, "frame": 1, "x": 3, "y": 4, "visible": 1},
                ]
            ).to_csv(delivery / "trajectory.csv", index=False)
            (delivery / "metadata.json").write_text(
                json.dumps({"fps": 30, "width": 640, "height": 360, "total_frames": 18}),
                encoding="utf-8",
            )
            (model_dir / "rnn.pt").write_bytes(b"checkpoint placeholder")
            pd.DataFrame(
                [
                    {
                        "model_name": "RNN",
                        "MAE (pixels)": 10.0,
                        "RMSE (pixels)": 12.0,
                        "ADE (pixels)": 14.0,
                        "FDE (pixels)": 18.0,
                    },
                    {
                        "model_name": "Transformer",
                        "MAE (pixels)": 8.0,
                        "RMSE (pixels)": 9.0,
                        "ADE (pixels)": 11.0,
                        "FDE (pixels)": 13.0,
                    },
                ]
            ).to_csv(graph_dir / "real_model_comparison.csv", index=False)

            snapshot = _project_snapshot(root)
            best_model, best_metric = _best_model(snapshot["real_comparison"])

            self.assertEqual(list(snapshot["deliveries"]), [2])
            self.assertEqual(snapshot["total_frames"], 18)
            self.assertEqual(list(snapshot["models"]), ["RNN"])
            self.assertEqual(best_model, "Transformer")
            self.assertEqual(best_metric, "ADE 11.00 px")
            self.assertEqual(len(snapshot["real_comparison_raw"]), 2)

    def test_dashboard_initializes_with_step14_assets(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            ultraedge = root / "outputs" / "ultraedge"
            hotspot = root / "outputs" / "virtual_hotspot"
            ultraedge.mkdir(parents=True)
            hotspot.mkdir(parents=True)
            with wave.open(str(ultraedge / "original_audio.wav"), "wb") as audio_file:
                audio_file.setnchannels(1)
                audio_file.setsampwidth(2)
                audio_file.setframerate(8000)
                audio_file.writeframes(b"\x00\x00" * 800)
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            for path in (
                ultraedge / "audio_waveform.png",
                ultraedge / "spike_detection.png",
                hotspot / "original_frame.png",
                hotspot / "virtual_hotspot.png",
            ):
                self.assertTrue(cv2.imwrite(str(path), image))
            (ultraedge / "edge_results.json").write_text(
                json.dumps(
                    {
                        "audio_spike_detected": True,
                        "audio_spike_time_sec": 0.1,
                        "visual_contact_time_range": [0.09, 0.11],
                        "synchronization_verified": False,
                    }
                ),
                encoding="utf-8",
            )
            (hotspot / "hotspot_results.json").write_text(
                json.dumps(
                    {
                        "estimated_region": [1, 2, 3, 4],
                        "reference_frame": 5,
                        "timestamp_sec": 0.2,
                    }
                ),
                encoding="utf-8",
            )

            dashboard = build_dashboard(root)

            self.assertIsInstance(dashboard, gr.Blocks)
            self.assertIn(
                "DRS Simulation",
                [
                    component.get("props", {}).get("label")
                    for component in dashboard.config.get("components", [])
                    if component.get("type") == "tabitem"
                ],
            )

    def test_standardizes_long_form_metrics(self):
        metrics = standardize_metrics(
            pd.DataFrame(
                [
                    {"model": "LSTM", "metric": "ADE (px)", "value": 20.0},
                    {"model": "LSTM", "metric": "FDE (px)", "value": 30.0},
                ]
            )
        )

        self.assertEqual(metrics.loc[0, "model"], "LSTM")
        self.assertEqual(metrics.loc[0, "ADE"], 20.0)
        self.assertEqual(metrics.loc[0, "FDE"], 30.0)

    def test_ultraedge_loads_saved_outputs_and_marks_unverified_timing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            folder = root / "outputs" / "ultraedge"
            folder.mkdir(parents=True)
            (folder / "original_audio.wav").write_bytes(b"audio")
            (folder / "audio_waveform.png").write_bytes(b"waveform")
            (folder / "spike_detection.png").write_bytes(b"spikes")
            (folder / "edge_results.json").write_text(
                json.dumps(
                    {
                        "audio_spike_detected": True,
                        "audio_spike_time_sec": 1.31,
                        "audio_spike_frame": 39,
                        "visual_contact_time_range": [1.1, 1.2],
                        "contact_status": "possible",
                        "edge_type": "audio",
                        "synchronization_verified": False,
                        "confidence": 0.72,
                    }
                ),
                encoding="utf-8",
            )

            audio, waveform, spikes, result, status, timing = _ultraedge_view(root)

            self.assertTrue(Path(audio).is_file())
            self.assertTrue(Path(waveform).is_file())
            self.assertTrue(Path(spikes).is_file())
            self.assertEqual(result["audio_spike_frame"], 39)
            self.assertIn("Loaded edge_results.json", status)
            self.assertIn("0.110 sec", timing)
            self.assertIn("UNVERIFIED", timing)
            self.assertIn("not confirmed contact", timing)

    def test_hotspot_outputs_are_loaded_from_separate_match_folder(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            folder = root / "outputs" / "virtual_hotspot"
            folder.mkdir(parents=True)
            original = folder / "original_frame.png"
            highlighted = folder / "virtual_hotspot.png"
            original.write_bytes(b"original")
            highlighted.write_bytes(b"highlight")
            (folder / "hotspot_results.json").write_text(
                json.dumps(
                    {
                        "estimated_region": {"x": 20, "y": 30, "width": 40, "height": 25},
                        "reference_frame": 120,
                        "timestamp_sec": 4.0,
                    }
                ),
                encoding="utf-8",
            )

            original_path, highlighted_path, result, status, summary = _hotspot_view(root)

            self.assertEqual(Path(original_path), original)
            self.assertEqual(Path(highlighted_path), highlighted)
            self.assertEqual(result["reference_frame"], 120)
            self.assertIn("separate match", status.lower())
            self.assertIn("RGB-based simulation", summary)
            self.assertIn("Gaussian highlighting", summary)

    def test_optional_cv_processor_receives_initial_point_when_supported(self):
        captured = {}

        def processor(video_path, output_dir, delivery_id=1, initial_point=None):
            captured.update(
                video_path=video_path,
                output_dir=output_dir,
                delivery_id=delivery_id,
                initial_point=initial_point,
            )
            return {"trajectory_csv": "trajectory.csv"}

        result = _run_video_processor(
            processor,
            "match.mp4",
            "outputs",
            delivery_id=3,
            initial_point=(120.5, 80.0),
        )

        self.assertEqual(result["trajectory_csv"], "trajectory.csv")
        self.assertEqual(captured["initial_point"], (120.5, 80.0))
        self.assertEqual(captured["delivery_id"], 3)

    def test_cv_processor_expected_signature_needs_no_optional_arguments(self):
        captured = {}

        def processor(video_path, output_dir, delivery_id=1):
            captured.update(video_path=video_path, output_dir=output_dir, delivery_id=delivery_id)
            return {"trajectory_csv": "trajectory.csv"}

        _run_video_processor(
            processor,
            "delivery.mp4",
            "outputs",
            delivery_id=2,
        )

        self.assertEqual(
            captured,
            {
                "video_path": "delivery.mp4",
                "output_dir": "outputs",
                "delivery_id": 2,
            },
        )

    def test_selected_forecast_returns_the_loaded_model_instance(self):
        model = object()
        record = {
            "trajectory": Path("trajectory.csv"),
            "metadata": Path("metadata.json"),
            "bounce": Path("bounce_results.json"),
        }
        forecasts = {7: {"RNN": {"origin_frame": 7}}}
        with (
            patch("app._load_video_dimensions", return_value=(640, 360)),
            patch("app._load_model_once", return_value=model),
            patch("app.prepare_delivery_predictions", return_value=forecasts),
            patch("app.load_bounce_event", return_value=(None, None)),
        ):
            selected = _selected_forecast(
                Path("."),
                {1: record},
                {"RNN": Path("rnn.pt")},
                1,
                "RNN",
                7,
            )

        self.assertIs(selected["model"], model)
        self.assertEqual(selected["forecast"], forecasts[7]["RNN"])

    def test_optional_initializer_state_is_forwarded_to_cv_processor(self):
        captured = {}

        def processor(video_path, output_dir, delivery_id=1, tracking_init=None):
            captured["tracking_init"] = tracking_init
            return {"ok": True}

        def initializer(video_path, initial_point):
            return {"video": video_path, "point": initial_point}

        _run_video_processor(
            processor,
            "match.mp4",
            "outputs",
            delivery_id=1,
            initial_point=(10.0, 20.0),
            initializer=initializer,
        )

        self.assertEqual(
            captured["tracking_init"],
            {"video": "match.mp4", "point": (10.0, 20.0)},
        )


if __name__ == "__main__":
    unittest.main()
