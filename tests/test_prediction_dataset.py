"""Tests for synthetic trajectory generation and leak-free dataset preparation."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.prediction.dataset import (
    CSV_COLUMNS,
    create_dataset_splits,
    create_real_evaluation_sequences,
    create_sliding_windows,
    export_dataset,
    generate_and_export_dataset,
    generate_dataset,
    load_real_deliveries,
    pad_delivery_sequences,
    split_delivery_ids,
    validate_dataset,
    visualize_real_deliveries,
)
from src.prediction.evaluate import masked_mean_squared_error


class SyntheticTrajectoryDatasetTests(unittest.TestCase):
    def test_generation_is_reproducible_and_obeys_contract(self):
        first = generate_dataset(num_deliveries=16, seed=17)
        second = generate_dataset(num_deliveries=16, seed=17)
        pd.testing.assert_frame_equal(first, second)

        self.assertEqual(list(first.columns), CSV_COLUMNS)
        self.assertEqual(first["delivery_id"].nunique(), 16)
        frame_counts = first.groupby("delivery_id")["frame"].count()
        self.assertTrue(frame_counts.between(18, 60).all())
        self.assertGreater(first["bounce"].sum(), 0)
        self.assertGreater(frame_counts.nunique(), 1)
        self.assertTrue(first["x"].between(0, 1279).all())
        self.assertTrue(first["y"].between(0, 719).all())
        self.assertTrue(first["confidence"].between(0, 1).all())
        validate_dataset(first, expected_deliveries=16)

    def test_eighteen_frames_and_both_supported_frame_rates(self):
        for fps in (30, 60):
            with self.subTest(fps=fps):
                data = generate_dataset(
                    num_deliveries=3,
                    seed=31,
                    fps=fps,
                    min_frames=18,
                    max_frames=18,
                )
                validate_dataset(data, fps=fps, expected_deliveries=3)
                self.assertTrue(data.groupby("delivery_id").size().eq(18).all())
                frame_six_time = data.loc[data["frame"] == 6, "time_sec"].iloc[0]
                self.assertAlmostEqual(frame_six_time, 6 / fps)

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
            self.assertEqual(split["X_mask"].shape, split["X"].shape[:2])
            self.assertEqual(split["y_mask"].shape, split["y"].shape[:2])
            self.assertEqual(split["start_frames"].shape, split["delivery_ids"].shape)
            self.assertTrue(np.all((split["X"] >= 0) & (split["X"] <= 1)))
            self.assertTrue(np.all((split["y"] >= 0) & (split["y"] <= 1)))
            self.assertTrue(split["X_mask"].all())
            self.assertTrue(split["y_mask"].all())
            self.assertTrue(set(split["delivery_ids"]).issubset(set(split["split_delivery_ids"])))
            self.assertTrue(
                set(split["padded_delivery_ids"]).issubset(set(split["split_delivery_ids"]))
            )
            self.assertEqual(split["padded_coordinates"].shape[1:], (60, 2))
            for index, delivery_id in enumerate(split["padded_delivery_ids"]):
                frame_count = int((data["delivery_id"] == delivery_id).sum())
                self.assertTrue(split["padded_frame_mask"][index, :frame_count].all())
                self.assertFalse(split["padded_frame_mask"][index, frame_count:].any())
                self.assertTrue(split["padded_visibility_mask"][index, :frame_count].all())
                self.assertFalse(split["padded_visibility_mask"][index, frame_count:].any())

        sequence_ids = {name: set(split["delivery_ids"]) for name, split in splits.items()}
        self.assertTrue(sequence_ids["train"].isdisjoint(sequence_ids["validation"]))
        self.assertTrue(sequence_ids["train"].isdisjoint(sequence_ids["test"]))
        self.assertTrue(sequence_ids["validation"].isdisjoint(sequence_ids["test"]))
        padded_ids = {
            name: set(split["padded_delivery_ids"])
            for name, split in splits.items()
        }
        self.assertTrue(padded_ids["train"].isdisjoint(padded_ids["validation"]))
        self.assertTrue(padded_ids["train"].isdisjoint(padded_ids["test"]))
        self.assertTrue(padded_ids["validation"].isdisjoint(padded_ids["test"]))

        for split in splits.values():
            delivery_id = split["delivery_ids"][0]
            start_frame = split["start_frames"][0]
            delivery = data[data["delivery_id"] == delivery_id].sort_values("frame")
            coordinates = delivery[["x", "y"]].to_numpy(dtype=np.float32) / np.array(
                [1279, 719], dtype=np.float32
            )
            input_start = int(start_frame)
            target_start = input_start + 10
            np.testing.assert_allclose(
                split["X"][0], coordinates[input_start:target_start], atol=1e-6
            )
            np.testing.assert_allclose(
                split["y"][0],
                coordinates[target_start : target_start + 5],
                atol=1e-6,
            )
            self.assertLess(input_start + 9, target_start)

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

    def test_missing_detections_use_masks_and_missing_targets_skip_metrics(self):
        data = generate_dataset(
            num_deliveries=3,
            seed=8,
            min_frames=18,
            max_frames=18,
        )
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
        self.assertEqual(sequences["X"].shape, (4, 10, 2))
        self.assertEqual(sequences["y"].shape, (4, 5, 2))
        self.assertFalse(sequences["X_mask"][3, 9])
        for start_frame, target_mask in zip(sequences["start_frames"], sequences["y_mask"]):
            target_frames = range(int(start_frame) + 10, int(start_frame) + 15)
            for index, frame in enumerate(target_frames):
                self.assertEqual(target_mask[index], frame != missing_frame)
        padded = pad_delivery_sequences(delivery)
        self.assertEqual(padded["coordinates"].shape, (1, 60, 2))
        self.assertTrue(padded["frame_mask"][0, :18].all())
        self.assertFalse(padded["frame_mask"][0, 18:].any())
        self.assertFalse(padded["visibility_mask"][0, missing_frame])
        self.assertTrue(padded["frame_mask"][0, missing_frame])
        np.testing.assert_array_equal(padded["coordinates"][0, missing_frame], 0)

        predictions = np.ones_like(sequences["y"])
        targets = np.zeros_like(sequences["y"])
        predictions[~sequences["y_mask"]] = 100
        expected_mse = np.mean(np.square(predictions[sequences["y_mask"]]))
        self.assertAlmostEqual(
            masked_mean_squared_error(targets, predictions, sequences["y_mask"]),
            expected_mse,
        )

        splits = create_dataset_splits(data, seed=8)
        delivery_one_sequences = np.concatenate(
            [
                split["delivery_ids"]
                for split in splits.values()
                if 1 in split["split_delivery_ids"]
            ]
        )
        self.assertEqual(len(delivery_one_sequences), 4)

        invalid_missing = data.copy()
        invalid_missing["x"] = invalid_missing["x"].astype(object)
        invalid_missing.loc[missing_mask, "x"] = "not-a-coordinate"
        with self.assertRaisesRegex(ValueError, "x values must be numeric or blank"):
            validate_dataset(invalid_missing)

    def test_short_deliveries_are_padded_and_masked(self):
        data = generate_dataset(
            num_deliveries=3,
            seed=12,
            min_frames=18,
            max_frames=18,
        )
        short_delivery = data[data["delivery_id"] == 1].head(8)
        sequences = create_sliding_windows(short_delivery)

        self.assertEqual(sequences["X"].shape, (1, 10, 2))
        self.assertEqual(sequences["y"].shape, (1, 5, 2))
        self.assertTrue(sequences["X_mask"][0, :8].all())
        self.assertFalse(sequences["X_mask"][0, 8:].any())
        self.assertFalse(sequences["y_mask"].any())
        np.testing.assert_array_equal(sequences["X"][0, 8:], 0)
        np.testing.assert_array_equal(sequences["y"], 0)

        mixed_length_data = pd.concat(
            (short_delivery, data[data["delivery_id"] != 1]),
            ignore_index=True,
        )
        padded_split = next(
            split
            for split in create_dataset_splits(mixed_length_data).values()
            if 1 in split["split_delivery_ids"]
        )
        padded_index = np.flatnonzero(padded_split["delivery_ids"] == 1)[0]
        self.assertFalse(padded_split["X_mask"][padded_index, 8:].any())
        self.assertFalse(padded_split["y_mask"][padded_index].any())
        trajectory_index = np.flatnonzero(padded_split["padded_delivery_ids"] == 1)[0]
        self.assertTrue(padded_split["padded_frame_mask"][trajectory_index, :8].all())
        self.assertFalse(padded_split["padded_frame_mask"][trajectory_index, 8:].any())

    def test_masked_metric_rejects_empty_visible_targets(self):
        targets = np.zeros((1, 2, 2))
        predictions = np.zeros_like(targets)
        mask = np.zeros((1, 2), dtype=bool)
        with self.assertRaisesRegex(ValueError, "no visible target frames"):
            masked_mean_squared_error(targets, predictions, mask)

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
                self.assertIn("X_mask_train", arrays)
                self.assertIn("y_validation", arrays)
                self.assertIn("y_mask_validation", arrays)
                self.assertIn("start_frames_test", arrays)
                self.assertIn("split_delivery_ids_test", arrays)
                self.assertIn("padded_coordinates_train", arrays)
                self.assertIn("padded_frame_mask_train", arrays)
                self.assertIn("padded_visibility_mask_train", arrays)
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


class RealDeliveryIntegrationTests(unittest.TestCase):
    def _write_delivery(
        self,
        root: Path,
        delivery_id: int,
        *,
        width: int,
        height: int,
        fps: int,
        missing_frames: set[int],
        include_bounce: bool = True,
    ) -> Path:
        delivery_dir = root / f"delivery_{delivery_id:02d}"
        delivery_dir.mkdir(parents=True)
        rows = []
        for frame in range(18):
            visible = int(frame not in missing_frames)
            rows.append(
                {
                    "delivery_id": delivery_id,
                    "frame": frame,
                    "time_sec": frame / fps,
                    "x": width * 0.15 + frame * 3 if visible else np.nan,
                    "y": height * 0.20 + frame * 2 if visible else np.nan,
                    "visible": visible,
                    "bounce": 0,
                    "confidence": np.nan,
                }
            )
        frame = pd.DataFrame(rows, columns=CSV_COLUMNS)
        if not include_bounce:
            frame = frame.drop(columns="bounce")
        frame.to_csv(delivery_dir / "trajectory.csv", index=False)
        with (delivery_dir / "metadata.json").open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "fps": fps,
                    "width": width,
                    "height": height,
                    "total_frames": 18,
                },
                file,
            )
        return delivery_dir

    def test_real_folders_load_as_separate_masked_evaluation_data(self):
        missing_frames = {4, 8, 9, 13, 14, 17}
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "outputs"
            self._write_delivery(
                root,
                2,
                width=640,
                height=360,
                fps=30,
                missing_frames=missing_frames,
                include_bounce=False,
            )
            self._write_delivery(
                root,
                3,
                width=320,
                height=180,
                fps=60,
                missing_frames=set(),
                include_bounce=False,
            )

            data, metadata = load_real_deliveries(root)
            self.assertEqual(set(metadata), {2, 3})
            self.assertEqual(
                metadata[2],
                {"fps": 30, "width": 640, "height": 360, "total_frames": 18},
            )
            self.assertEqual(metadata[3]["fps"], 60)
            delivery_02 = data[data["delivery_id"] == 2].sort_values("frame")
            self.assertEqual(int(delivery_02["visible"].sum()), 12)
            self.assertEqual(
                set(delivery_02.loc[delivery_02["visible"] == 0, "frame"]),
                missing_frames,
            )
            self.assertTrue(data["confidence"].isna().all())
            self.assertTrue(data["bounce"].isna().all())

            sequences = create_real_evaluation_sequences(data, metadata)
            delivery_02_windows = np.flatnonzero(sequences["delivery_ids"] == 2)
            delivery_03_windows = np.flatnonzero(sequences["delivery_ids"] == 3)
            self.assertEqual(len(delivery_02_windows), 4)
            self.assertEqual(len(delivery_03_windows), 4)
            first_window = delivery_02_windows[0]
            np.testing.assert_allclose(
                sequences["X"][first_window, 0],
                [96 / 639, 72 / 359],
                atol=1e-6,
            )
            second_resolution_window = delivery_03_windows[0]
            np.testing.assert_allclose(
                sequences["X"][second_resolution_window, 0],
                [48 / 319, 36 / 179],
                atol=1e-6,
            )
            self.assertFalse(sequences["X_mask"][first_window, 4])
            self.assertFalse(sequences["X_mask"][first_window, 8])
            for index in delivery_02_windows:
                start = int(sequences["start_frames"][index])
                expected_mask = [
                    frame not in missing_frames
                    for frame in range(start + 10, start + 15)
                ]
                np.testing.assert_array_equal(sequences["y_mask"][index], expected_mask)
            self.assertNotIn("X_train", sequences)
            self.assertEqual(set(sequences["padded_delivery_ids"]), {2, 3})

            plots = visualize_real_deliveries(
                data,
                metadata,
                Path(temporary_directory) / "graphs",
            )
            self.assertEqual(set(plots), {2, 3})
            self.assertTrue(plots[2].is_file())
            self.assertTrue(plots[3].is_file())

    def test_invisible_estimated_bounce_keeps_detection_missing_and_is_real_only(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "outputs"
            delivery_dir = self._write_delivery(
                root,
                2,
                width=640,
                height=360,
                fps=30,
                missing_frames={9},
                include_bounce=True,
            )
            trajectory_path = delivery_dir / "trajectory.csv"
            trajectory = pd.read_csv(trajectory_path)
            trajectory.loc[trajectory["frame"] == 9, "bounce"] = 1
            trajectory.to_csv(trajectory_path, index=False)
            with (delivery_dir / "bounce_results.json").open(
                "w", encoding="utf-8"
            ) as file:
                json.dump(
                    {"frame": 9, "estimated_x": 321, "estimated_y": 177},
                    file,
                )

            data, metadata = load_real_deliveries(root)
            bounce_row = data[(data["delivery_id"] == 2) & (data["frame"] == 9)].iloc[0]
            self.assertEqual(bounce_row["visible"], 0)
            self.assertEqual(bounce_row["bounce"], 1)
            self.assertTrue(pd.isna(bounce_row["x"]))
            self.assertTrue(pd.isna(bounce_row["y"]))

            with self.assertRaisesRegex(ValueError, "bounce events must be visible"):
                validate_dataset(data, width=640, height=360, fps=30)

            sequences = create_real_evaluation_sequences(data, metadata)
            first_window = np.flatnonzero(
                (sequences["delivery_ids"] == 2) & (sequences["start_frames"] == 0)
            )[0]
            self.assertFalse(sequences["X_mask"][first_window, 9])
            np.testing.assert_array_equal(sequences["X"][first_window, 9], [0, 0])

            padded_delivery = np.flatnonzero(
                sequences["padded_delivery_ids"] == 2
            )[0]
            self.assertFalse(sequences["padded_visibility_mask"][padded_delivery, 9])
            np.testing.assert_array_equal(
                sequences["padded_coordinates"][padded_delivery, 9],
                [0, 0],
            )


if __name__ == "__main__":
    unittest.main()
