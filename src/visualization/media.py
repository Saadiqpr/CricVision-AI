"""Stage browser-ready media outside the shared Drive before Gradio serves it."""

from __future__ import annotations

import base64
import hashlib
import html
import json
import mimetypes
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps


class MediaError(RuntimeError):
    """Raised when a source asset cannot be prepared for browser playback."""


class MediaCache:
    """Content-addressed runtime cache containing only dashboard display assets."""

    def __init__(
        self,
        project_root: str | Path,
        cache_root: str | Path | None = None,
    ) -> None:
        self.project_root = Path(project_root).expanduser().resolve()
        if cache_root is None:
            scope = hashlib.sha256(
                str(self.project_root).encode("utf-8")
            ).hexdigest()[:16]
            cache_root = Path(tempfile.gettempdir()) / "cricvision-media" / scope
        self.root = Path(cache_root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    @property
    def allowed_paths(self) -> list[str]:
        """Return the sole Gradio file-serving directory, never the project root."""
        return [str(self.root)]

    @staticmethod
    def _digest(source: Path) -> str:
        digest = hashlib.sha256()
        with source.open("rb") as media_file:
            for block in iter(lambda: media_file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _stage_file(
        self,
        source: str | Path,
        category: str,
        suffix: str | None = None,
    ) -> Path:
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Media file not found: {source_path}")
        folder = self.root / category
        folder.mkdir(parents=True, exist_ok=True)
        extension = (suffix or source_path.suffix).lower()
        if extension and not extension.startswith("."):
            extension = f".{extension}"
        destination = folder / f"{self._digest(source_path)}{extension}"
        if source_path != destination and not destination.is_file():
            shutil.copyfile(source_path, destination)
        return destination

    def image(self, source: str | Path | None) -> Image.Image | None:
        """Stage and decode an image into PIL so the browser needs no file URL."""
        if source is None:
            return None
        staged = self._stage_file(source, "images")
        try:
            with Image.open(staged) as image:
                return ImageOps.exif_transpose(image).convert("RGB").copy()
        except (OSError, ValueError) as error:
            raise MediaError(f"Could not decode image {Path(source).name}: {error}") from error

    @staticmethod
    def _probe(source: Path) -> dict[str, Any]:
        ffprobe = shutil.which("ffprobe")
        if ffprobe is None:
            raise MediaError("ffprobe is required to validate browser media.")
        try:
            completed = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-show_entries",
                    "stream=codec_type,codec_name,pix_fmt,sample_rate,channels",
                    "-of",
                    "json",
                    str(source),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            result = json.loads(completed.stdout)
        except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
            detail = getattr(error, "stderr", None) or str(error)
            raise MediaError(f"Could not inspect media {source.name}: {detail}") from error
        return result

    @staticmethod
    def _video_stream(info: dict[str, Any]) -> dict[str, Any] | None:
        return next(
            (
                stream
                for stream in info.get("streams", [])
                if stream.get("codec_type") == "video"
            ),
            None,
        )

    @staticmethod
    def _verify_video_decode(source: Path) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise MediaError("ffmpeg is required to validate video decoding.")
        try:
            subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-i",
                    str(source),
                    "-f",
                    "null",
                    "-",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError) as error:
            detail = getattr(error, "stderr", None) or str(error)
            raise MediaError(f"Could not decode staged video {source.name}: {detail}") from error

    def video(self, source: str | Path | None) -> Path | None:
        """Stage a video as MP4/H.264/yuv420p for browser and proxy playback."""
        if source is None:
            return None
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Video file not found: {source_path}")
        info = self._probe(source_path)
        stream = self._video_stream(info)
        if stream is None:
            raise MediaError(f"No video stream found in {source_path.name}.")

        destination = (
            self.root / "videos" / f"{self._digest(source_path)}.mp4"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        browser_compatible = (
            source_path.suffix.lower() == ".mp4"
            and stream.get("codec_name") == "h264"
            and stream.get("pix_fmt") == "yuv420p"
        )
        if browser_compatible:
            if source_path != destination and not destination.is_file():
                shutil.copyfile(source_path, destination)
        elif not destination.is_file():
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise MediaError(
                    "ffmpeg is required to convert videos to browser-compatible H.264."
                )
            temporary = destination.with_name(f"{destination.stem}.tmp.mp4")
            try:
                subprocess.run(
                    [
                        ffmpeg,
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(source_path),
                        "-map",
                        "0:v:0",
                        "-map",
                        "0:a?",
                        "-vf",
                        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-crf",
                        "22",
                        "-pix_fmt",
                        "yuv420p",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "128k",
                        "-movflags",
                        "+faststart",
                        str(temporary),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                converted_info = self._probe(temporary)
                converted_stream = self._video_stream(converted_info)
                if (
                    converted_stream is None
                    or converted_stream.get("codec_name") != "h264"
                    or converted_stream.get("pix_fmt") != "yuv420p"
                ):
                    raise MediaError("Transcoded video is not H.264/yuv420p.")
                temporary.replace(destination)
            except (OSError, subprocess.CalledProcessError) as error:
                detail = getattr(error, "stderr", None) or str(error)
                raise MediaError(
                    f"Could not transcode {source_path.name}: {detail}"
                ) from error
            finally:
                temporary.unlink(missing_ok=True)
        self._verify_video_decode(destination)
        return destination

    @staticmethod
    def _is_playable_pcm_wav(source: Path) -> bool:
        try:
            with wave.open(str(source), "rb") as audio_file:
                playable = (
                    audio_file.getcomptype() == "NONE"
                    and audio_file.getsampwidth() == 2
                    and audio_file.getnchannels() in (1, 2)
                    and audio_file.getframerate() > 0
                    and audio_file.getnframes() > 0
                )
                expected_bytes = (
                    audio_file.getnframes()
                    * audio_file.getnchannels()
                    * audio_file.getsampwidth()
                )
                decoded_bytes = len(audio_file.readframes(audio_file.getnframes()))
                return playable and decoded_bytes == expected_bytes
        except (OSError, wave.Error):
            return False

    def audio(self, source: str | Path | None) -> Path | None:
        """Stage decoded PCM WAV audio and reject empty or unreadable tracks."""
        if source is None:
            return None
        source_path = Path(source).expanduser().resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {source_path}")
        destination = self.root / "audio" / f"{self._digest(source_path)}.wav"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if source_path.suffix.lower() == ".wav" and self._is_playable_pcm_wav(source_path):
            if source_path != destination and not destination.is_file():
                shutil.copyfile(source_path, destination)
        elif not destination.is_file():
            ffmpeg = shutil.which("ffmpeg")
            if ffmpeg is None:
                raise MediaError("ffmpeg is required to decode audio to PCM WAV.")
            temporary = destination.with_name(f"{destination.stem}.tmp.wav")
            try:
                subprocess.run(
                    [
                        ffmpeg,
                        "-v",
                        "error",
                        "-y",
                        "-i",
                        str(source_path),
                        "-map",
                        "0:a:0",
                        "-vn",
                        "-ac",
                        "2",
                        "-ar",
                        "44100",
                        "-c:a",
                        "pcm_s16le",
                        str(temporary),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                if not self._is_playable_pcm_wav(temporary):
                    raise MediaError("Decoded audio is empty or not PCM WAV.")
                temporary.replace(destination)
            except (OSError, subprocess.CalledProcessError) as error:
                detail = getattr(error, "stderr", None) or str(error)
                raise MediaError(
                    f"Could not decode {source_path.name}: {detail}"
                ) from error
            finally:
                temporary.unlink(missing_ok=True)
        if not self._is_playable_pcm_wav(destination):
            raise MediaError(f"Staged WAV is not playable: {destination.name}")
        return destination


def embedded_media_html(
    source: str | Path | None,
    media_type: str,
    *,
    max_bytes: int = 8 * 1024 * 1024,
) -> str:
    """Return a self-contained HTML player for small media as a proxy fallback."""
    if source is None:
        return "<p>Embedded playback is unavailable.</p>"
    media_path = Path(source)
    if not media_path.is_file():
        return "<p>Embedded playback is unavailable: staged file is missing.</p>"
    if media_path.stat().st_size > max_bytes:
        return (
            "<p>Inline fallback omitted because this media file is larger than "
            f"{max_bytes // (1024 * 1024)} MiB. Use the Gradio player or download.</p>"
        )
    mime_type, _ = mimetypes.guess_type(media_path.name)
    expected_type = "video/mp4" if media_type == "video" else "audio/wav"
    if media_type not in {"video", "audio"} or mime_type != expected_type:
        raise ValueError(f"Unsupported embedded media type: {media_type}")
    encoded = base64.b64encode(media_path.read_bytes()).decode("ascii")
    title = html.escape(media_path.name)
    if media_type == "video":
        return (
            f'<video controls playsinline preload="metadata" aria-label="{title}" '
            'style="width:100%;max-height:480px;background:#071321;border-radius:12px">'
            f'<source src="data:{expected_type};base64,{encoded}" type="{expected_type}">'
            "</video>"
        )
    return (
        f'<audio controls preload="metadata" aria-label="{title}" '
        'style="width:100%">'
        f'<source src="data:{expected_type};base64,{encoded}" type="{expected_type}">'
        "</audio>"
    )
