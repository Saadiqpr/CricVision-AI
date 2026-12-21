"""Tests for masked RNN/LSTM training, inference, and evaluation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.models.lstm import LSTMModel
from src.models.rnn import RNNModel
from src.prediction.evaluate import (
    compute_trajectory_metrics,
    constant_velocity_baseline,
    plot_prediction_comparison,
)
from src.prediction.predict import (
    load_trained_model,
    predict_normalized_batch,
    predict_trajectory,
)
from src.prediction.train import load_npz_splits, set_random_seed, train_model


class TrajectoryModelTests(unittest.TestCase):
    def test_rnn_and_lstm_return_five_steps_and_use_visibility_features(self):
        coordinates = torch.rand(3, 10, 2)
        visibility_mask = torch.ones(3, 10, dtype=torch.bool)
        visibility_mask[:, 4] = False
        masked_variant = coordinates.clone()
        masked_variant[:, 4] = float("nan")

        for model_type in (RNNModel, LSTMModel):
            with self.subTest(model=model_type.__name__):
                model = model_type()
                model.eval()
                self.assertEqual(model.hidden_size, 64)
                self.assertEqual(model.num_layers, 2)
                self.assertEqual(model.dropout, 0.2)
                output = model(coordinates, visibility_mask)
                masked_output = model(masked_variant, visibility_mask)
                self.assertEqual(output.shape, (3, 5, 2))
                torch.testing.assert_close(output, masked_output)

    def test_pixel_metrics_ignore_missing_targets(self):
        targets = np.zeros((1, 2, 2), dtype=np.float32)
        predictions = np.asarray([[[0.1, 0.2], [100.0, 100.0]]], dtype=np.float32)
        target_mask = np.asarray([[True, False]])

        metrics = compute_trajectory_metrics(
            targets,
            predictions,
            target_mask,
            width=101,
            height=51,
        )
        self.assertAlmostEqual(metrics["mae"], 10.0, places=5)
        self.assertAlmostEqual(metrics["rmse"], 10.0, places=5)
        self.assertAlmostEqual(metrics["ade"], np.sqrt(200.0), places=5)
        self.assertAlmostEqual(metrics["fde"], np.sqrt(200.0), places=5)

    def test_constant_velocity_baseline_skips_missing_input_frames(self):
        inputs = np.zeros((1, 10, 2), dtype=np.float32)
        inputs[0, 6] = [0.2, 0.2]
        inputs[0, 8] = [0.4, 0.4]
        mask = np.zeros((1, 10), dtype=bool)
        mask[0, [6, 8]] = True

        predictions = constant_velocity_baseline(inputs, mask)
        np.testing.assert_allclose(
            predictions[0],
            [[0.6, 0.6], [0.7, 0.7], [0.8, 0.8], [0.9, 0.9], [1.0, 1.0]],
            atol=1e-6,
        )

    def test_small_training_checkpoint_reload_and_resolution_aware_prediction(self):
        rng = np.random.default_rng(7)
        train_split = {
            "X": rng.random((8, 10, 2), dtype=np.float32),
            "y": rng.random((8, 5, 2), dtype=np.float32),
            "X_mask": np.ones((8, 10), dtype=bool),
            "y_mask": np.ones((8, 5), dtype=bool),
        }
        validation_split = {
            "X": rng.random((4, 10, 2), dtype=np.float32),
            "y": rng.random((4, 5, 2), dtype=np.float32),
            "X_mask": np.ones((4, 10), dtype=bool),
            "y_mask": np.ones((4, 5), dtype=bool),
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "splits.npz"
            np.savez_compressed(
                archive_path,
                **{
                    f"{key}_{split}": value
                    for split, data in (
                        ("train", train_split),
                        ("validation", validation_split),
                        ("test", validation_split),
                    )
                    for key, value in data.items()
                },
            )
            loaded_splits = load_npz_splits(archive_path)
            self.assertEqual(loaded_splits["train"]["X"].shape, (8, 10, 2))

            checkpoint_path = root / "rnn.pt"
            set_random_seed(17)
            model = RNNModel(hidden_size=8, num_layers=1, dropout=0.0)
            result = train_model(
                model,
                loaded_splits["train"],
                loaded_splits["validation"],
                checkpoint_path,
                batch_size=4,
                max_epochs=2,
                patience=2,
                seed=17,
                device="cpu",
            )
            self.assertTrue(checkpoint_path.is_file())
            self.assertTrue(result["history_path"].is_file())
            self.assertTrue(result["loss_plot_path"].is_file())
            self.assertEqual(len(result["history"]["train_loss"]), 2)

            restored_model = load_trained_model(checkpoint_path, device="cpu")
            normalized_inputs = loaded_splits["test"]["X"][:2]
            input_mask = loaded_splits["test"]["X_mask"][:2]
            normalized_predictions = predict_normalized_batch(
                restored_model,
                normalized_inputs,
                input_mask,
            )
            self.assertEqual(normalized_predictions.shape, (2, 5, 2))
            prediction_plot = plot_prediction_comparison(
                normalized_inputs,
                input_mask,
                loaded_splits["test"]["y"][:2],
                loaded_splits["test"]["y_mask"][:2],
                normalized_predictions,
                root / "prediction_comparison.png",
                width=640,
                height=360,
            )
            self.assertTrue(prediction_plot.is_file())

            pixel_observations = normalized_inputs[0] * np.asarray([639, 359])
            pixel_mask = input_mask[0].copy()
            pixel_mask[3] = False
            pixel_observations[3] = np.nan
            small_resolution_predictions = predict_trajectory(
                restored_model,
                pixel_observations,
                pixel_mask,
                width=640,
                height=360,
            )
            large_resolution_predictions = predict_trajectory(
                restored_model,
                pixel_observations * np.asarray([1279 / 639, 719 / 359]),
                pixel_mask,
                width=1280,
                height=720,
            )
            self.assertEqual(small_resolution_predictions.shape, (5, 2))
            np.testing.assert_allclose(
                large_resolution_predictions,
                small_resolution_predictions * np.asarray([1279 / 639, 719 / 359]),
                rtol=1e-5,
                atol=1e-4,
            )

            lstm_checkpoint_path = root / "lstm.pt"
            set_random_seed(19)
            lstm = LSTMModel(hidden_size=8, num_layers=1, dropout=0.0)
            lstm_result = train_model(
                lstm,
                loaded_splits["train"],
                loaded_splits["validation"],
                lstm_checkpoint_path,
                batch_size=4,
                max_epochs=1,
                patience=1,
                seed=19,
                device="cpu",
            )
            self.assertTrue(lstm_checkpoint_path.is_file())
            self.assertTrue(lstm_result["loss_plot_path"].is_file())
            restored_lstm = load_trained_model(lstm_checkpoint_path, device="cpu")
            self.assertEqual(
                predict_normalized_batch(
                    restored_lstm,
                    normalized_inputs,
                    input_mask,
                ).shape,
                (2, 5, 2),
            )


if __name__ == "__main__":
    unittest.main()
