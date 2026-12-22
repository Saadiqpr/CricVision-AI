"""Dashboard initialization and saved-result discovery tests."""

import json
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import cv2
import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from app import (
    EXPERIMENTAL_MODE,
    REVIEWED_MODE,
    _best_model,
    _active_video_output_dir,
    _active_frame_range,
    _analyze_active_video_audio,
    _eligible_upload_origin,
    _load_model_once,
    _hotspot_view,
    _plot_trajectory_analytics,
    _preferred_delivery_frame,
    _process_experimental_upload,
    _project_snapshot,
    _reviewed_active_state,
    _run_video_processor,
    _selected_forecast,
    _tracking_quality,
    _upload_active_state,
    _validate_tracking_config,
    _ultraedge_view,
    _video_properties,
    build_dashboard,
    launch_dashboard,
    resolve_project_root,
    standardize_metrics,
)
from src.visualization.media import MediaCache


class DashboardTests(unittest.TestCase):
    def test_project_root_defaults_to_app_directory(self):
        self.assertEqual(
            resolve_project_root(),
            Path(__file__).resolve().parents[1],
        )

    def test_dashboard_checkpoints_load_once_on_cpu(self):
        _load_model_once.cache_clear()
        try:
            with patch("app.load_trained_model") as load_model:
                _load_model_once("checkpoint.pt")
                _load_model_once("checkpoint.pt")

            load_model.assert_called_once_with("checkpoint.pt", device="cpu")
        finally:
            _load_model_once.cache_clear()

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
                tabs[:3],
                [
                    "Dashboard",
                    "Match Analysis",
                    "AI Laboratory",
                ],
            )
            for expected_tab in (
                "Model Performance",
                "Trajectory Analytics",
                "Hawk-Eye Simulation",
                "UltraEdge",
                "Virtual Hot Spot",
            ):
                self.assertIn(expected_tab, tabs)
            video_mode = next(
                component["props"]
                for component in dashboard.config["components"]
                if component.get("props", {}).get("label") == "Analysis mode"
            )
            self.assertEqual(video_mode["value"], REVIEWED_MODE)
            self.assertEqual(
                [choice[0] for choice in video_mode["choices"]],
                [REVIEWED_MODE, EXPERIMENTAL_MODE],
            )

    def test_transformer_default_and_delivery_specific_analytics_range(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            delivery = root / "outputs" / "delivery_02"
            models = root / "outputs" / "trained_models"
            delivery.mkdir(parents=True)
            models.mkdir(parents=True)
            pd.DataFrame(
                [
                    {"frame": frame, "x": frame, "y": frame, "visible": 1}
                    for frame in range(18)
                ]
            ).to_csv(delivery / "trajectory.csv", index=False)
            (delivery / "metadata.json").write_text(
                json.dumps({"width": 640, "height": 360, "total_frames": 18}),
                encoding="utf-8",
            )
            (models / "transformer_best.pt").write_bytes(b"checkpoint")

            dashboard = build_dashboard(root)
            components = dashboard.config["components"]
            transformer_dropdowns = [
                component
                for component in components
                if component.get("props", {}).get("label") == "Prediction model"
            ]
            analytics_delivery = next(
                component
                for component in components
                if component.get("props", {}).get("label") == "Delivery"
            )
            analytics_frame = next(
                component
                for component in components
                if component.get("props", {}).get("label") == "Forecast origin frame"
            )
            self.assertTrue(transformer_dropdowns)
            self.assertTrue(
                all(component["props"]["value"] == "Transformer" for component in transformer_dropdowns)
            )
            self.assertEqual(analytics_frame["props"]["maximum"], 17)
            self.assertEqual(analytics_frame["props"]["value"], 12)
            self.assertEqual(_preferred_delivery_frame({"trajectory": delivery / "trajectory.csv"}), (17, 12))

            self.assertTrue(
                any(
                    analytics_delivery["id"] in dependency["inputs"]
                    and analytics_frame["id"] in dependency["outputs"]
                    for dependency in dashboard.config["dependencies"]
                )
            )
            self.assertTrue(
                any(
                    dependency["api_name"] == "load_selected_delivery_analytics"
                    and analytics_frame["id"] in dependency["outputs"]
                    for dependency in dashboard.config["dependencies"]
                )
            )

    def test_active_video_frame_range_uses_source_video_length(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video_dir = root / "data" / "raw_videos"
            delivery_dir = root / "outputs" / "delivery_01"
            video_dir.mkdir(parents=True)
            delivery_dir.mkdir(parents=True)
            video_path = video_dir / "delivery_01.mp4"
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25,
                (32, 24),
            )
            for frame in range(21):
                writer.write(np.full((24, 32, 3), frame, dtype=np.uint8))
            writer.release()
            trajectory_path = delivery_dir / "trajectory.csv"
            pd.DataFrame(
                [{"frame": frame, "x": frame, "y": frame, "visible": 1}
                 for frame in range(10)]
            ).to_csv(trajectory_path, index=False)
            metadata_path = delivery_dir / "metadata.json"
            metadata_path.write_text(
                json.dumps({"width": 32, "height": 24, "total_frames": 10}),
                encoding="utf-8",
            )
            state = _reviewed_active_state(
                root,
                1,
                {
                    1: {
                        "directory": delivery_dir,
                        "trajectory": trajectory_path,
                        "metadata": metadata_path,
                        "bounce": delivery_dir / "bounce_results.json",
                    }
                },
            )

            self.assertEqual(_active_frame_range(state), (20, 0))

    def test_trajectory_error_plot_excludes_invisible_future_targets(self):
        actual = np.asarray(
            [
                [11.0, 0.0],
                [np.nan, np.nan],
                [13.0, 0.0],
                [np.nan, np.nan],
                [15.0, 0.0],
            ]
        )
        forecast = {
            "input_frames": np.arange(10),
            "input_mask": np.ones(10, dtype=bool),
            "input_coordinates": np.column_stack((np.arange(10), np.arange(10))),
            "actual_frames": np.arange(11, 16),
            "actual_mask": np.asarray([True, False, True, False, True]),
            "actual_coordinates": actual,
            "predicted_coordinates": np.asarray(
                [[10.0, 0.0], [12.0, 0.0], [12.0, 0.0], [14.0, 0.0], [14.0, 0.0]]
            ),
            "origin_frame": 10,
        }

        _, _, _, error_plot = _plot_trajectory_analytics(forecast, None, None)

        self.assertEqual(list(error_plot.data[0].x), [11, 13, 15])
        self.assertTrue(np.isfinite(np.asarray(error_plot.data[0].y)).all())

    def test_dashboard_uses_pil_for_saved_image_components(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            graph_dir = root / "outputs" / "graphs"
            graph_dir.mkdir(parents=True)
            Image.new("RGB", (12, 8), (20, 200, 100)).save(
                graph_dir / "transformer_training_loss.png"
            )
            dashboard = build_dashboard(root)
            components = dashboard.config["components"]
            gallery = next(
                component
                for component in components
                if component.get("props", {}).get("label") == "Saved training loss graphs"
            )
            self.assertEqual(gallery["props"]["type"], "pil")
            gallery_items = gallery["props"]["value"]
            self.assertEqual(len(gallery_items), 1)
            self.assertEqual(gallery_items[0]["caption"], "transformer_training_loss.png")
            self.assertNotIn(
                str(root),
                gallery_items[0]["image"]["path"],
            )
            for component in components:
                if component.get("type") == "image":
                    self.assertIn(component["props"]["type"], {"pil", "numpy"})

    def test_launch_allows_only_the_dedicated_media_cache_and_never_shares(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project = Path(temporary_directory)
            cache = MediaCache(project, project / "runtime-media")
            mocked_dashboard = unittest.mock.Mock()
            mocked_dashboard.queue.return_value = mocked_dashboard
            with (
                patch("app.build_dashboard", return_value=mocked_dashboard),
                patch("app.MediaCache", return_value=cache),
            ):
                launch_dashboard(project, server_port=7861)

            launch_arguments = mocked_dashboard.launch.call_args.kwargs
            self.assertEqual(launch_arguments["allowed_paths"], [str(cache.root)])
            self.assertNotIn(str(project), launch_arguments["allowed_paths"])
            self.assertFalse(launch_arguments["share"])
            self.assertEqual(launch_arguments["server_name"], "127.0.0.1")
            self.assertFalse(launch_arguments["inbrowser"])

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
                "Hawk-Eye Simulation",
                [
                    component.get("props", {}).get("label")
                    for component in dashboard.config.get("components", [])
                    if component.get("type") == "tabitem"
                ],
            )
            component_labels = {
                component.get("props", {}).get("label")
                for component in dashboard.config["components"]
            }
            component_values = [
                component.get("props", {}).get("value")
                for component in dashboard.config["components"]
            ]
            self.assertIn("Analyze active video audio", component_values)
            self.assertIn("Manual RGB simulation replay", component_labels)
            self.assertIn("Click the ball to add an anchor", component_labels)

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
            with wave.open(str(folder / "original_audio.wav"), "wb") as audio_file:
                audio_file.setnchannels(1)
                audio_file.setsampwidth(2)
                audio_file.setframerate(8000)
                audio_file.writeframes(b"\x00\x00" * 800)
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(folder / "audio_waveform.png"), image))
            self.assertTrue(cv2.imwrite(str(folder / "spike_detection.png"), image))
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
            self.assertEqual(waveform.size, (16, 16))
            self.assertEqual(spikes.size, (16, 16))
            self.assertEqual(result["audio_spike_frame"], 39)
            self.assertIn("Loaded edge_results.json", status)
            self.assertIn("0.110 sec", timing)
            self.assertIn("UNVERIFIED", timing)
            self.assertIn("not confirmed contact", timing)

    def test_active_video_audio_analysis_is_isolated_and_unverified(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            silent_video = root / "silent.mp4"
            writer = cv2.VideoWriter(
                str(silent_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25,
                (32, 24),
            )
            for frame in range(15):
                writer.write(np.full((24, 32, 3), frame, dtype=np.uint8))
            writer.release()
            video_with_audio = root / "delivery.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(silent_video),
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=1500:duration=0.1,apad=pad_dur=0.5",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    str(video_with_audio),
                ],
                check=True,
                capture_output=True,
            )
            state = {
                **_upload_active_state(video_with_audio),
                "selected_frame": 3,
            }
            media = MediaCache(root, root / "runtime-media")

            audio, waveform, spikes, result, status, timing, updated = (
                _analyze_active_video_audio(root, state, media)
            )

            self.assertTrue(Path(audio).is_file())
            self.assertIsNotNone(waveform)
            self.assertFalse(result["synchronization_verified"])
            self.assertEqual(
                result["contact_status"],
                "Inconclusive",
            )
            self.assertIn("UNVERIFIED", timing)
            self.assertIn("not establish ball contact", status)
            self.assertTrue(Path(updated["edge_results_path"]).is_file())
            self.assertTrue(
                Path(updated["edge_results_path"]).is_relative_to(
                    root / "outputs" / "active_video_demos"
                )
            )
            self.assertEqual(
                Path(updated["edge_results_path"]).parent,
                _active_video_output_dir(root, video_with_audio) / "ultraedge",
            )
            self.assertFalse((root / "outputs" / "ultraedge" / "edge_results.json").exists())

    def test_active_video_audio_handles_silent_video_without_fake_outputs(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video = root / "silent.mp4"
            writer = cv2.VideoWriter(
                str(video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                25,
                (32, 24),
            )
            for frame in range(12):
                writer.write(np.full((24, 32, 3), frame, dtype=np.uint8))
            writer.release()

            audio, waveform, _, result, status, _, updated = _analyze_active_video_audio(
                root,
                _upload_active_state(video),
                MediaCache(root, root / "runtime-media"),
            )

            self.assertIsNone(audio)
            self.assertIsNone(waveform)
            self.assertIsNone(result)
            self.assertIn("No audio stream was detected", status)
            self.assertIsNone(updated["audio_path"])

    def test_video_properties_reports_missing_unsupported_and_undecodable_files(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            with self.assertRaises(FileNotFoundError):
                _video_properties(root / "missing.mp4")

            unsupported = root / "clip.txt"
            unsupported.write_text("not a video", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Unsupported video format"):
                _video_properties(unsupported)

            undecodable = root / "broken.mp4"
            undecodable.write_text("not a video", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Could not open video"):
                _video_properties(undecodable)

    def test_hotspot_outputs_are_loaded_from_separate_match_folder(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            folder = root / "outputs" / "virtual_hotspot"
            folder.mkdir(parents=True)
            original = folder / "original_frame.png"
            highlighted = folder / "virtual_hotspot.png"
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(original), image))
            self.assertTrue(cv2.imwrite(str(highlighted), image))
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

            original_image, highlighted_image, result, status, summary = _hotspot_view(root)

            self.assertEqual(original_image.size, (16, 16))
            self.assertEqual(highlighted_image.size, (16, 16))
            self.assertEqual(result["reference_frame"], 120)
            self.assertIn("separate match", status.lower())
            self.assertIn("RGB-based simulation", summary)
            self.assertIn("Gaussian highlighting", summary)

    def test_hotspot_uses_combined_image_when_reference_is_missing(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            folder = root / "outputs" / "virtual_hotspot"
            folder.mkdir(parents=True)
            combined = folder / "virtual_hotspot.png"
            self.assertTrue(
                cv2.imwrite(str(combined), np.full((12, 14, 3), 80, dtype=np.uint8))
            )
            (folder / "hotspot_results.json").write_text(
                json.dumps({"estimated_region": [1, 2, 3, 4]}),
                encoding="utf-8",
            )

            original, highlighted, _, status, _ = _hotspot_view(root)

            self.assertEqual(original.size, (14, 12))
            self.assertIsNone(highlighted)
            self.assertIn("combined virtual_hotspot.png", status)
            self.assertIn("displayed once", status)
            self.assertNotIn("not found", status)

    def test_semi_automatic_config_matches_documented_tracking_json_contract(self):
        config = _validate_tracking_config(
            '{"color":"red","anchors":{"2":[420,65],"3":[395,105]}}'
        )
        self.assertEqual(
            config,
            {
                "color": "red",
                "anchors": {"2": [420.0, 65.0], "3": [395.0, 105.0]},
            },
        )
        with self.assertRaisesRegex(ValueError, "consecutive"):
            _validate_tracking_config('{"anchors":{"2":[10,20],"4":[30,40]}}')

    def test_cv_processor_receives_tracking_json_and_documented_signature(self):
        captured = {}
        config = _validate_tracking_config(
            '{"anchors":{"2":[10,20],"3":[12,24]}}'
        )

        def processor(video_path, output_dir, delivery_id=1):
            captured.update(
                video_path=video_path,
                output_dir=output_dir,
                delivery_id=delivery_id,
            )
            return {"trajectory_csv": "trajectory.csv"}

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            result = _run_video_processor(
                processor,
                "match.mp4",
                output_dir,
                delivery_id=3,
                tracking_config=config,
            )

            self.assertEqual(result["trajectory_csv"], "trajectory.csv")
            self.assertEqual(captured["video_path"], "match.mp4")
            self.assertEqual(captured["output_dir"], str(output_dir))
            self.assertEqual(captured["delivery_id"], 3)
            self.assertEqual(
                json.loads((output_dir / "tracking.json").read_text(encoding="utf-8")),
                config,
            )

    def test_delivery_02_coverage_and_forecast_window_from_handoff(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            trajectory_path = root / "trajectory.csv"
            metadata_path = root / "metadata.json"
            missing = {4, 8, 9, 13, 14, 17}
            pd.DataFrame(
                [
                    {
                        "frame": frame,
                        "x": None if frame in missing else 100 + frame,
                        "y": None if frame in missing else 200 + frame,
                        "visible": int(frame not in missing),
                    }
                    for frame in range(18)
                ]
            ).to_csv(trajectory_path, index=False)
            metadata_path.write_text(
                json.dumps(
                    {
                        "fps": 30,
                        "width": 640,
                        "height": 360,
                        "total_frames": 18,
                        "visible_frames": 12,
                    }
                ),
                encoding="utf-8",
            )

            quality = _tracking_quality(trajectory_path, metadata_path)

            self.assertAlmostEqual(quality["coverage"], 12 / 18)
            self.assertEqual(quality["detected_frames"], [f for f in range(18) if f not in missing])
            self.assertEqual(quality["missing_frames"], [4, 8, 9, 13, 14, 17])
            self.assertEqual(_eligible_upload_origin(quality), 12)

    def test_experimental_upload_suppresses_prediction_at_2151_percent_coverage(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            upload = root / "match.mp4"
            upload.write_bytes(b"video")

            def processor(video_path, output_dir, delivery_id=1):
                output = Path(output_dir)
                missing = set(range(20, 93))
                pd.DataFrame(
                    [
                        {
                            "frame": frame,
                            "x": None if frame in missing else frame,
                            "y": None if frame in missing else frame,
                            "visible": int(frame not in missing),
                        }
                        for frame in range(93)
                    ]
                ).to_csv(output / "trajectory.csv", index=False)
                (output / "metadata.json").write_text(
                    json.dumps({"total_frames": 93, "visible_frames": 20}),
                    encoding="utf-8",
                )
                return {
                    "trajectory_csv": "trajectory.csv",
                    "metadata_json": "metadata.json",
                    "annotated_video": None,
                }

            with patch("app.visualize_delivery") as visualizer:
                result = _process_experimental_upload(
                    root,
                    upload,
                    processor,
                    {},
                    "Baseline",
                    1,
                )

            visualizer.assert_not_called()
            self.assertAlmostEqual(result["coverage"], 20 / 93 * 100)
            self.assertIn("21.51%", result["status"])
            self.assertIn("Prediction suppressed", result["prediction_message"])
            self.assertIn(
                "outputs/experimental_uploads",
                Path(result["source_video"]).as_posix(),
            )
            self.assertFalse((root / "outputs" / "delivery_01").exists())

    def test_experimental_delivery_02_runs_only_with_eligible_masked_window(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            upload = root / "delivery_02.mp4"
            upload.write_bytes(b"video")
            missing = {4, 8, 9, 13, 14, 17}

            def processor(video_path, output_dir, delivery_id=1):
                output = Path(output_dir)
                pd.DataFrame(
                    [
                        {
                            "frame": frame,
                            "x": None if frame in missing else 100 + frame,
                            "y": None if frame in missing else 200 + frame,
                            "visible": int(frame not in missing),
                        }
                        for frame in range(18)
                    ]
                ).to_csv(output / "trajectory.csv", index=False)
                (output / "metadata.json").write_text(
                    json.dumps(
                        {
                            "total_frames": 18,
                            "visible_frames": 12,
                            "tracking_method": "semi_automatic",
                        }
                    ),
                    encoding="utf-8",
                )
                return {
                    "trajectory_csv": "trajectory.csv",
                    "metadata_json": "metadata.json",
                    "bounce_results": {
                        "bounce_frame": 9,
                        "x": None,
                        "y": None,
                    },
                }

            def fake_visualize_delivery(**kwargs):
                self.assertEqual(kwargs["origin_frame"], 12)
                self.assertTrue(
                    kwargs["trajectory"].is_relative_to(
                        root / "outputs" / "experimental_uploads"
                    )
                )
                return {
                    "annotated_video": kwargs["output_dir"] / "annotated.mp4",
                    "origin_frame": 12,
                    "prediction_records": {
                        12: {"Baseline": {"prediction_error_px": 3.25}}
                    },
                    "bounce_point": None,
                    "bounce_frame": None,
                }

            with patch("app.visualize_delivery", side_effect=fake_visualize_delivery) as visualizer:
                result = _process_experimental_upload(
                    root,
                    upload,
                    processor,
                    {},
                    "Baseline",
                    1,
                )

            visualizer.assert_called_once()
            self.assertAlmostEqual(result["coverage"], 12 / 18 * 100)
            self.assertIn("Detected frames (12)", result["tracking_details"])
            self.assertIn("Missing frames (6):** 4, 8, 9, 13, 14, 17", result["tracking_details"])
            self.assertIn("3.25 px", result["prediction_message"])
            self.assertIn(
                "experimental_uploads",
                Path(result["source_video"]).parts,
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

if __name__ == "__main__":
    unittest.main()
