"""Tests for illustrative 3D trajectory and LBW visualizations."""

import unittest

import numpy as np

from src.visualization.lbw import simulate_lbw
from src.visualization.simulation_3d import build_trajectory_3d_figure


class Simulation3DTests(unittest.TestCase):
    def test_builds_pitch_with_masked_observations_and_replay(self):
        observed = np.column_stack(
            (np.linspace(0.35, 0.55, 10), np.linspace(0.7, 0.4, 10))
        )
        mask = np.ones(10, dtype=bool)
        mask[3] = False
        observed[3] = np.nan
        predicted = np.column_stack(
            (np.linspace(0.56, 0.62, 5), np.linspace(0.38, 0.3, 5))
        )

        figure = build_trajectory_3d_figure(
            observed,
            mask,
            predicted,
            observed_frames=np.arange(10),
            predicted_frames=np.arange(10, 15),
            bounce_point=(0.5, 0.5),
            bounce_frame=5,
            delivery_id=2,
            model_name="Transformer",
        )

        names = {trace.name for trace in figure.data}
        self.assertIn("Stumps at both ends", names)
        self.assertIn("Cricket field", names)
        self.assertIn("Pitch", names)
        self.assertIn("Observed", names)
        self.assertIn("Predicted", names)
        self.assertIn("Estimated bounce", names)
        self.assertEqual(len(figure.frames), 15)
        self.assertGreaterEqual(figure.layout.height, 600)
        self.assertFalse(figure.layout.scene.xaxis.visible)
        self.assertFalse(figure.layout.scene.yaxis.visible)
        self.assertFalse(figure.layout.scene.zaxis.visible)
        observed_trace = next(trace for trace in figure.data if trace.name == "Observed")
        self.assertIsNone(observed_trace.x[3])
        bounce_trace_index = figure.frames[0].traces[2]
        self.assertEqual(figure.frames[0].data[2].x, ())
        self.assertEqual(figure.frames[5].data[2].x, (float((0.5 - 0.5) * 3.66),))
        self.assertEqual(figure.frames[5].traces[2], bounce_trace_index)
        self.assertIn("not physically calibrated", figure.layout.title.text)
        self.assertEqual(figure.layout.updatemenus[0].buttons[0].label, "Play")
        self.assertEqual(figure.layout.updatemenus[0].buttons[1].label, "Replay")
        self.assertIn(
            "Bowler camera",
            [button.label for button in figure.layout.updatemenus[1].buttons],
        )
        figure.to_json()

    def test_slow_motion_control_scales_animation_duration(self):
        observed = np.full((10, 2), 0.5)
        predicted = np.full((5, 2), 0.5)

        figure = build_trajectory_3d_figure(
            observed,
            np.ones(10, dtype=bool),
            predicted,
            slow_motion_factor=5,
        )

        self.assertEqual(figure.layout.updatemenus[0].buttons[0].args[1]["frame"]["duration"], 200)

    def test_rejects_mismatched_visibility_mask(self):
        with self.assertRaisesRegex(ValueError, "observed_mask"):
            build_trajectory_3d_figure(
                np.zeros((10, 2)),
                np.ones(9, dtype=bool),
                np.zeros((5, 2)),
            )

    def test_future_bounce_is_hidden_until_its_frame_in_replay(self):
        observed = np.full((10, 2), 0.5)
        predicted = np.full((5, 2), 0.5)
        figure = build_trajectory_3d_figure(
            observed,
            np.ones(10, dtype=bool),
            predicted,
            observed_frames=np.arange(10),
            predicted_frames=np.arange(10, 15),
            bounce_point=(0.5, 0.5),
            bounce_frame=12,
        )

        static_bounce = next(trace for trace in figure.data if trace.name == "Estimated bounce")
        self.assertEqual(static_bounce.x, ())
        self.assertEqual(figure.frames[11].data[2].x, ())
        self.assertEqual(len(figure.frames[12].data[2].x), 1)


class LBWSimulationTests(unittest.TestCase):
    def test_marks_an_intersection_with_wicket_area_as_simulated_hit(self):
        result, figure = simulate_lbw(
            [[0.4, 0.45], [0.5, 0.55], [0.6, 0.65]],
            stump_alignment=0.5,
        )

        self.assertEqual(result["status"], "simulated hit")
        self.assertAlmostEqual(result["intersection"]["x"], 0.5)
        self.assertTrue(figure.data)
        self.assertIn("not an official decision", result["disclaimer"])

    def test_marks_outside_path_as_simulated_miss(self):
        result, _ = simulate_lbw([[0.1, 0.5], [0.2, 0.5], [0.3, 0.5]])

        self.assertEqual(result["status"], "simulated miss")
        self.assertIsNone(result["intersection"])

    def test_returns_insufficient_data_when_prediction_is_missing(self):
        result, figure = simulate_lbw(None)

        self.assertEqual(result["status"], "insufficient data")
        self.assertTrue(
            any(
                "Select a delivery" in annotation.text
                for annotation in figure.layout.annotations
            )
        )
        self.assertEqual(len(figure.layout.shapes), 8)

    def test_does_not_connect_across_missing_prediction_frames(self):
        result, figure = simulate_lbw(
            [[0.4, 0.5], [np.nan, np.nan], [0.6, 0.5]]
        )

        self.assertEqual(result["status"], "insufficient data")
        self.assertFalse(figure.data)

    def test_rejects_invalid_stump_alignment(self):
        with self.assertRaisesRegex(ValueError, "stump_alignment"):
            simulate_lbw([[0.5, 0.5], [0.6, 0.5]], stump_alignment=1.2)


if __name__ == "__main__":
    unittest.main()
