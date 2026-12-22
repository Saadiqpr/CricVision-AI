"""Tests for past-only delivery forecasts and video visualization outputs."""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.visualization.trajectory import (
    prepare_delivery_predictions,
    visualize_delivery,
)


class RecordingPredictor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.output = torch.nn.Parameter(torch.zeros(5, 2))
        self.calls = []

    def forward(self, coordinates, visibility_mask):
        self.calls.append(
            (
                coordinates.detach().cpu().clone(),
                visibility_mask.detach().cpu().clone(),
            )
        )
        return self.output.unsqueeze(0).expand(coordinates.shape[0], -1, -1)


class TrajectoryVisualizationTests(unittest.TestCase):
    @staticmethod
    def _trajectory(delivery_ids=(2,)):
        rows = []
        for delivery_id in delivery_ids:
            for frame in range(18):
                visible = int(frame not in {4, 8, 13})
                rows.append(
                    {
                        "delivery_id": delivery_id,
                        "frame": frame,
                        "x": (
                            3 + frame * 2
                            if visible
                            else (58 if frame == 4 else np.nan)
                        ),
                        "y": 5 + frame if visible else np.nan,
                        "visible": visible,
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def _write_video(path: Path, *, width: int = 64, height: int = 48) -> None:
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            30.0,
            (width, height),
        )
        if not writer.isOpened():
            writer.release()
            raise RuntimeError("OpenCV MP4 encoder is unavailable for the test video")
        try:
            for frame_number in range(18):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                frame[:, :] = (30 + frame_number, 45, 70)
                writer.write(frame)
        finally:
            writer.release()

    def test_delivery_selection_visibility_and_past_only_inputs(self):
        trajectory = self._trajectory(delivery_ids=(2, 3))
        model = RecordingPredictor()
        predictors = {
            "RNN": model,
            "LSTM": model,
            "Attention-LSTM": model,
            "Transformer": model,
            "Baseline": "baseline",
        }

        forecasts = prepare_delivery_predictions(
            trajectory,
            predictors,
            width=64,
            height=48,
            delivery_id=2,
        )

        self.assertEqual(len(forecasts), 9)
        self.assertEqual(set(forecasts[9]), set(predictors))
        first_input, first_mask = model.calls[0]
        self.assertEqual(first_input.shape, (9, 10, 2))
        self.assertFalse(first_mask[0, 4])
        torch.testing.assert_close(first_input[0, 4], torch.zeros(2))
        np.testing.assert_allclose(
            first_input[0, :4].numpy(),
            np.asarray(
                [
                    [3 / 63, 5 / 47],
                    [5 / 63, 6 / 47],
                    [7 / 63, 7 / 47],
                    [9 / 63, 8 / 47],
                ],
                dtype=np.float32,
            ),
        )
        self.assertEqual(forecasts[9]["Transformer"]["actual_frames"].tolist(), [10, 11, 12, 13, 14])
        self.assertFalse(forecasts[9]["Transformer"]["actual_mask"][3])
        expected_error = np.linalg.norm(
            forecasts[9]["Transformer"]["actual_coordinates"][
                forecasts[9]["Transformer"]["actual_mask"]
            ],
            axis=1,
        ).mean()
        self.assertAlmostEqual(
            forecasts[9]["Transformer"]["prediction_error_px"],
            expected_error,
            places=5,
        )

        with self.assertRaisesRegex(ValueError, "delivery_id is required"):
            prepare_delivery_predictions(
                trajectory,
                {"Transformer": model},
                width=64,
                height=48,
            )

    def test_video_png_bounce_and_slow_motion_exports(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            video_path = root / "delivery.mp4"
            self._write_video(video_path)
            output_dir = root / "visualizations"

            artifacts = visualize_delivery(
                video_path,
                self._trajectory(),
                {
                    "Transformer": RecordingPredictor(),
                    "Baseline": "baseline",
                },
                output_dir,
                delivery_id=2,
                model_name="Transformer",
                comparison_frame=9,
                bounce_results={
                    "delivery_id": 2,
                    "estimated_bounce_point": {"x": 28, "y": 22},
                },
                slow_motion_factor=2.0,
            )

            self.assertTrue(artifacts["annotated_video"].is_file())
            self.assertTrue(artifacts["comparison_plot"].is_file())
            self.assertEqual(artifacts["delivery_id"], 2)
            self.assertEqual(set(artifacts["prediction_records"][9]), {"Transformer", "Baseline"})

            capture = cv2.VideoCapture(str(artifacts["annotated_video"]))
            try:
                self.assertTrue(capture.isOpened())
                self.assertAlmostEqual(capture.get(cv2.CAP_PROP_FPS), 15.0, delta=1.0)
                self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 18)
                success, frame = capture.read()
                self.assertTrue(success)
                self.assertEqual(frame.shape[:2], (48, 64))
            finally:
                capture.release()


if __name__ == "__main__":
    unittest.main()
