"""Dashboard initialization and saved-result discovery tests."""

import json
import tempfile
import unittest
from pathlib import Path

import gradio as gr
import pandas as pd

from app import (
    _best_model,
    _project_snapshot,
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


if __name__ == "__main__":
    unittest.main()
