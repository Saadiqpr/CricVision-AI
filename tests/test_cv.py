"""Run from the project root with python -m unittest discover -s tests -p test_cv.py"""

import csv, json, subprocess, tempfile, unittest, wave
from pathlib import Path
from unittest.mock import patch
import cv2
import numpy as np
from src.computer_vision import process_video
from src.computer_vision.pipeline import HEADER
from src.computer_vision.review import use_reviewed_csv
from src.computer_vision.virtual_hotspot import (
    export_manual_replay,
    generate_virtual_hotspot,
)


class PipelineTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.clip = self.root / "ball.mp4"
        writer = cv2.VideoWriter(
            str(self.clip), cv2.VideoWriter_fourcc(*"mp4v"), 25, (320, 200)
        )
        for i in range(15):
            frame = np.full((200, 320, 3), 60, np.uint8)
            if i != 4:
                cv2.circle(
                    frame, (255 - 12 * i, 160 - 14 * abs(i - 8)), 6, (30, 30, 225), -1
                )
            writer.write(frame)
        writer.release()

    def test_silent(self):
        out = process_video(self.clip, self.root / "s", 7)
        self.assertEqual(
            set(out),
            set(
                "trajectory_csv metadata_json annotated_video bounce_results edge_results audio_waveform virtual_hotspot".split()
            ),
        )
        self.assertIsNone(out["audio_waveform"])
        self.assertIsNone(out["virtual_hotspot"])
        self.assertIsNone(out["edge_results"])
        self.assertFalse((self.root / "s" / "original_audio.wav").exists())
        self.assertTrue(Path(out["annotated_video"]).stat().st_size)
        with open(out["trajectory_csv"]) as f:
            r = csv.DictReader(f)
            self.assertEqual(r.fieldnames, HEADER)
            rows = list(r)
        self.assertEqual(len(rows), 15)
        self.assertEqual(
            (rows[4]["visible"], rows[4]["x"], rows[4]["y"]), ("0", "", "")
        )
        self.assertGreaterEqual(sum(int(r["visible"]) for r in rows), 12)
        self.assertEqual(rows[8]["bounce"], "1")
        for i, r in enumerate(rows):
            if r["visible"] == "1":
                self.assertLess(abs(int(r["x"]) - (255 - 12 * i)), 3)
        use_reviewed_csv(self.clip, out["trajectory_csv"], self.root / "replay", 7)
        again = process_video(self.clip, self.root / "replay", 7)
        self.assertEqual(
            Path(out["trajectory_csv"]).read_bytes(),
            Path(again["trajectory_csv"]).read_bytes(),
        )

    def test_sound(self):
        a = self.root / "withsound.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(self.clip),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1500:duration=0.05,adelay=200,apad=pad_dur=0.35",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                str(a),
            ],
            check=True,
        )
        out = process_video(a, self.root / "a")
        js = json.loads(Path(out["edge_results"]).read_text())
        self.assertEqual(js["contact_status"], "Inconclusive")
        self.assertTrue(any(abs(p["time_sec"] - 0.22) < 0.05 for p in js["spikes"]))
        self.assertTrue(Path(out["audio_waveform"]).stat().st_size)
        with wave.open(str(self.root / "a" / "original_audio.wav"), "rb") as audio_file:
            self.assertEqual(audio_file.getframerate(), 44100)
            self.assertGreater(audio_file.getnframes(), 0)

    def test_manual_virtual_hotspot_replay_is_h264_and_not_contact_detection(self):
        result = export_manual_replay(
            self.clip,
            self.root / "hotspot_replay",
            {"frame": 7, "x": 171, "y": 146},
            radius=12,
            intensity=0.8,
            fade_frames=2,
        )

        video = Path(result["video"])
        self.assertTrue(video.is_file())
        probe = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_name,pix_fmt",
                "-of",
                "json",
                str(video),
            ],
            text=True,
        )
        stream = json.loads(probe)["streams"][0]
        self.assertEqual(stream["codec_name"], "h264")
        self.assertEqual(stream["pix_fmt"], "yuv420p")
        manifest = json.loads(Path(result["results"]).read_text())
        self.assertFalse(manifest["contact_confirmed"])
        self.assertGreaterEqual(result["tracked_frames"], 1)

    def test_manual(self):
        (self.root / "tracking.json").write_text(
            json.dumps(
                {
                    "anchors": {"0": [255, 48], "1": [243, 62], "4": None},
                    "bounce_frame": 4,
                }
            )
        )
        with patch(
            "src.computer_vision.pipeline.render",
            side_effect=RuntimeError("test unavailable renderer"),
        ):
            with self.assertWarns(UserWarning):
                out = process_video(self.clip, self.root)
        self.assertIsNone(out["annotated_video"])
        self.assertIsNone(json.loads(Path(out["bounce_results"]).read_text())["x"])
        self.assertEqual(
            generate_virtual_hotspot(np.zeros((80, 100, 3), np.uint8), 50, 50).shape,
            (80, 100),
        )

    def test_hotspot(self):
        (self.root / "tracking.json").write_text(
            json.dumps({"hotspot": {"frame": 2, "x": 231, "y": 76}})
        )
        out = process_video(self.clip, self.root)
        self.assertEqual(cv2.imread(out["virtual_hotspot"]).shape, (200, 640, 3))
        info = json.loads((self.root / "hotspot_results.json").read_text())
        self.assertFalse(info["contact_confirmed"])
        self.assertTrue(info["simulation"])

    def test_invalid_region(self):
        (self.root / "tracking.json").write_text(
            json.dumps({"hotspot": {"frame": 22, "x": 1, "y": 2}})
        )
        with self.assertWarns(UserWarning):
            out = process_video(self.clip, self.root)
        self.assertIsNone(out["virtual_hotspot"])
        self.assertTrue(Path(out["trajectory_csv"]).exists())
