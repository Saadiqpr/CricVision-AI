"""Tests for synthetic trajectory generation and leak-free dataset preparation."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction.dataset import (
    CSV_COLUMNS,
    create_dataset_splits,
    create_sliding_windows,
    export_dataset,
    generate_and_export_dataset,
    generate_dataset,
    split_delivery_ids,
    validate_dataset,
)


class SyntheticTrajectoryDatasetTests(unittest.TestCase):
    def test_generation_is_reproducible_and_obeys_contract(self):
        first = generate_dataset(num_deliveries=16, seed=17)
        second = generate_dataset(num_deliveries=16, seed=17)
        pd.testing.assert_frame_equal(first, second)

        self.assertEqual(list(first.columns), CSV_COLUMNS)
        self.assertEqual(first["delivery_id"].nunique(), 16)
        frame_counts = first.groupby("delivery_id")["frame"].count()
        self.assertTrue(frame_counts.between(30, 60).all())
        self.assertTrue(first.groupby("delivery_id")["bounce"].sum().ge(1).all())
        self.assertTrue(first["x"].between(0, 1279).all())
        self.assertTrue(first["y"].between(0, 719).all())
        self.assertTrue(first["confidence"].between(0, 1).all())
        validate_dataset(first, expected_deliveries=16)

    def test_delivery_splits_precede_windowing_without_leakage(self):
        data = generate_dataset(num_deliveries=40, seed=29)
        id_splits = split_delivery_ids(data["delivery_id"].unique(), seed=29)
        self.assertEqual(
            {name: len(ids) for name, ids in id_splits.items()},
            {"train": 28, "validation": 6, "test": 6},
        )
        self.assertTrue(set(id_splits["train"]).isdisjoint(id_splits["validation"]))
        self.assertTrue(set(id_splits["train"]).isdisjoint(id_splits["test"]))
        self.assertTrue(set(id_splits["validation"]).isdisjoint(id_splits["test"]))

        splits = create_dataset_splits(data, seed=29)
        for name, split in splits.items():
            self.assertGreater(len(split["X"]), 0)
            self.assertEqual(split["X"].shape[1:], (10, 2))
            self.assertEqual(split["y"].shape[1:], (5, 2))
            self.assertTrue(np.all((split["X"] >= 0) & (split["X"] <= 1)))
            self.assertTrue(np.all((split["y"] >= 0) & (split["y"] <= 1)))
            self.assertTrue(set(split["delivery_ids"]).issubset(set(split["split_delivery_ids"])))

        sequence_ids = {name: set(split["delivery_ids"]) for name, split in splits.items()}
        self.assertTrue(sequence_ids["train"].isdisjoint(sequence_ids["validation"]))
        self.assertTrue(sequence_ids["train"].isdisjoint(sequence_ids["test"]))
        self.assertTrue(sequence_ids["validation"].isdisjoint(sequence_ids["test"]))

    def test_validation_rejects_bad_coordinates_and_flags(self):
        data = generate_dataset(num_deliveries=3, seed=5)

        invalid_coordinate = data.copy()
        invalid_coordinate.loc[0, "x"] = 1280
        with self.assertRaisesRegex(ValueError, "within the original video dimensions"):
            validate_dataset(invalid_coordinate)

        invalid_flag = data.copy()
        invalid_flag.loc[0, "bounce"] = 2
        with self.assertRaisesRegex(ValueError, "bounce values must be binary"):
            validate_dataset(invalid_flag)

    def test_missing_detections_are_allowed_but_excluded_from_windows(self):
        data = generate_dataset(num_deliveries=3, seed=8)
        missing_frame = 12
        missing_mask = (data["delivery_id"] == 1) & (data["frame"] == missing_frame)
        data.loc[missing_mask, ["x", "y"]] = np.nan
        data.loc[missing_mask, "visible"] = 0
        validate_dataset(data)

        blank_coordinates = data.copy()
        blank_coordinates["x"] = blank_coordinates["x"].astype(object)
        blank_coordinates["y"] = blank_coordinates["y"].astype(object)
        blank_coordinates.loc[missing_mask, ["x", "y"]] = ""
        validate_dataset(blank_coordinates)

        delivery = data[data["delivery_id"] == 1]
        sequences = create_sliding_windows(delivery)
        frame_count = len(delivery)
        total_windows = frame_count - 10 - 5 + 1
        excluded_windows = min(missing_frame, frame_count - 15) - max(
            0, missing_frame - 14
        ) + 1
        self.assertEqual(len(sequences["X"]), total_windows - excluded_windows)

        splits = create_dataset_splits(data, seed=8)
        delivery_one_sequences = np.concatenate(
            [
                split["delivery_ids"]
                for split in splits.values()
                if 1 in split["split_delivery_ids"]
            ]
        )
        self.assertEqual(len(delivery_one_sequences), len(sequences["X"]))

        invalid_missing = data.copy()
        invalid_missing["x"] = invalid_missing["x"].astype(object)
        invalid_missing.loc[missing_mask, "x"] = "not-a-coordinate"
        with self.assertRaisesRegex(ValueError, "x values must be numeric or blank"):
            validate_dataset(invalid_missing)

    def test_exports_numpy_splits_and_visualizations_to_configurable_paths(self):
        data = generate_dataset(num_deliveries=12, seed=11)
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            csv_path = output_dir / "drive" / "synthetic" / "trajectories.csv"
            numpy_path = output_dir / "drive" / "trajectories" / "sequences.npz"
            graph_dir = output_dir / "drive" / "graphs"
            paths = export_dataset(data, csv_path, numpy_path, seed=11)

            self.assertEqual(list(pd.read_csv(paths["csv"]).columns), CSV_COLUMNS)
            with np.load(paths["numpy"]) as arrays:
                self.assertIn("X_train", arrays)
                self.assertIn("y_validation", arrays)
                self.assertIn("split_delivery_ids_test", arrays)
                train_ids = set(arrays["delivery_ids_train"])
                validation_ids = set(arrays["delivery_ids_validation"])
                test_ids = set(arrays["delivery_ids_test"])
                self.assertTrue(train_ids.isdisjoint(validation_ids))
                self.assertTrue(train_ids.isdisjoint(test_ids))
                self.assertTrue(validation_ids.isdisjoint(test_ids))

            generated = generate_and_export_dataset(
                num_deliveries=12,
                seed=11,
                csv_path=output_dir / "second" / "trajectories.csv",
                numpy_path=output_dir / "second" / "sequences.npz",
                graphs_dir=graph_dir,
            )
            self.assertTrue(generated["trajectory_plot"].is_file())
            self.assertTrue(generated["bounce_plot"].is_file())
            self.assertTrue(generated["csv"].is_file())
            self.assertTrue(generated["numpy"].is_file())


if __name__ == "__main__":
    unittest.main()
