"""Verify runtime media staging and Gradio's actual file responses."""

import shutil
import socket
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

import cv2
import gradio as gr
import numpy as np
from PIL import Image

from src.visualization.media import MediaCache, embedded_media_html


class MediaServingTests(unittest.TestCase):
    def test_images_are_staged_and_returned_as_pil(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            project = Path(temporary_directory) / "drive-data"
            project.mkdir()
            source = project / "waveform.png"
            Image.new("RGB", (10, 8), (18, 201, 138)).save(source)
            cache = MediaCache(project, Path(temporary_directory) / "runtime-media")

            displayed = cache.image(source)

            self.assertIsInstance(displayed, Image.Image)
            self.assertEqual(displayed.size, (10, 8))
            self.assertEqual(displayed.getpixel((0, 0)), (18, 201, 138))
            self.assertEqual(cache.allowed_paths, [str(cache.root)])
            self.assertNotIn(str(project), cache.allowed_paths)

    def test_embedded_fallback_is_self_contained_for_small_media(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            audio = Path(temporary_directory) / "sound.wav"
            with wave.open(str(audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(8000)
                stream.writeframes(b"\x00\x00" * 800)

            fallback = embedded_media_html(audio, "audio")
            oversized = embedded_media_html(audio, "audio", max_bytes=1)

            self.assertIn("data:audio/wav;base64,", fallback)
            self.assertIn("<audio controls", fallback)
            self.assertIn("Inline fallback omitted", oversized)

    def test_compressed_audio_is_decoded_to_playable_pcm(self):
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            self.skipTest("ffmpeg is required for compressed-audio conversion.")
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_wav = root / "source.wav"
            compressed = root / "source.m4a"
            with wave.open(str(source_wav), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(8000)
                stream.writeframes(b"\x10\x00" * 800)
            subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(source_wav),
                    "-c:a",
                    "aac",
                    str(compressed),
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            staged = MediaCache(root, root / "runtime-media").audio(compressed)

            self.assertTrue(MediaCache._is_playable_pcm_wav(staged))
            with wave.open(str(staged), "rb") as stream:
                self.assertEqual(stream.getcomptype(), "NONE")
                self.assertGreater(stream.getnframes(), 0)

    def test_gradio_serves_staged_video_and_audio_with_browser_mime_types(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_video = root / "drive-data" / "delivery.mp4"
            source_audio = root / "drive-data" / "original_audio.wav"
            source_video.parent.mkdir()
            writer = cv2.VideoWriter(
                str(source_video),
                cv2.VideoWriter_fourcc(*"mp4v"),
                12,
                (32, 24),
            )
            for frame_index in range(4):
                frame = np.full((24, 32, 3), frame_index * 30, dtype=np.uint8)
                writer.write(frame)
            writer.release()
            with wave.open(str(source_audio), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(8000)
                stream.writeframes(b"\x00\x00" * 800)

            cache = MediaCache(root, root / "runtime-media")
            staged_video = cache.video(source_video)
            staged_audio = cache.audio(source_audio)
            self.assertIsNotNone(staged_video)
            self.assertIsNotNone(staged_audio)
            video_stream = cache._video_stream(cache._probe(staged_video))
            self.assertEqual(video_stream["codec_name"], "h264")
            self.assertEqual(video_stream["pix_fmt"], "yuv420p")
            with wave.open(str(staged_audio), "rb") as stream:
                self.assertGreater(stream.getnframes(), 0)

            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            dashboard = gr.Blocks()
            with dashboard:
                gr.Video(value=str(staged_video))
                gr.Audio(value=str(staged_audio), type="filepath")
            _, local_url, _ = dashboard.launch(
                server_name="127.0.0.1",
                server_port=port,
                share=False,
                allowed_paths=cache.allowed_paths,
                prevent_thread_lock=True,
                quiet=True,
            )
            try:
                responses = {}
                for media_path in (staged_video, staged_audio):
                    url = (
                        local_url.rstrip("/")
                        + "/gradio_api/file="
                        + quote(str(media_path), safe="/")
                    )
                    with urlopen(url, timeout=10) as response:
                        self.assertEqual(response.status, 200)
                        responses[media_path.suffix] = (
                            response.headers.get_content_type(),
                            response.read(),
                        )

                self.assertEqual(responses[".mp4"][0], "video/mp4")
                self.assertTrue(responses[".mp4"][1].startswith(b"\x00\x00\x00"))
                self.assertEqual(responses[".wav"][0], "audio/wav")
                self.assertEqual(
                    responses[".wav"][1],
                    staged_audio.read_bytes(),
                )

                source_url = (
                    local_url.rstrip("/")
                    + "/gradio_api/file="
                    + quote(str(source_audio), safe="/")
                )
                with self.assertRaises(HTTPError) as denied:
                    urlopen(source_url, timeout=10)
                self.assertIn(denied.exception.code, (403, 404))
            finally:
                dashboard.close()


if __name__ == "__main__":
    unittest.main()
