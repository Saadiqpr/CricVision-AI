"""Experimental audio spikes. No edge or impact classification."""

import json
import shutil
import subprocess
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from matplotlib.figure import Figure


def analyze(path, out, times, start):
    def run(*args):
        return subprocess.check_output(args, stderr=subprocess.PIPE)

    streams = json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=index",
            "-of",
            "json",
            str(path),
        )
    )
    if not streams.get("streams"):
        (out / "original_audio.wav").unlink(missing_ok=True)
        return None, None
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise FileNotFoundError("FFmpeg is required to extract audio playback.")
    audio_path = out / "original_audio.wav"
    subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-y",
            "-i",
            str(path),
            "-map",
            "0:a:0",
            "-vn",
            "-ac",
            "1",
            "-ar",
            "44100",
            "-c:a",
            "pcm_s16le",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rate = 44100
    raw = run(
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(rate),
        "-f",
        "f32le",
        "pipe:1",
    )
    signal = np.frombuffer(raw, dtype="<f4")
    if len(signal) < 441:
        return None, None
    offset = None
    if start is not None:
        info = json.loads(
            run(
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-read_intervals",
                "%+#8",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time",
                "-of",
                "json",
                str(path),
            )
        )
        first = (info.get("frames") or [{}])[0].get("best_effort_timestamp_time")
        if first is not None:
            offset = float(first) - start
    filtered = sosfiltfilt(
        butter(4, [500, 8000], btype="bandpass", fs=rate, output="sos"), signal
    )
    energy = np.sqrt(np.convolve(filtered**2, np.ones(441) / 441, mode="same"))
    median = np.median(energy)
    mad = max(float(np.median(abs(energy - median))), 1e-7)
    peaks = find_peaks(
        energy, height=median + 6 * mad, prominence=3 * mad, distance=4410
    )[0]
    events = []
    for p in peaks:
        t = float(p / rate)
        vt = None if offset is None else t + offset
        frame = (
            int(np.argmin(abs(times - vt)))
            if vt is not None and 0 <= vt <= times[-1]
            else None
        )
        events.append(
            dict(audio_time_sec=t, time_sec=vt, frame=frame, rms=float(energy[p]))
        )
    fig = Figure(figsize=(11, 3.4), layout="constrained")
    ax = fig.subplots()
    ax.plot(np.arange(len(filtered)) / rate, filtered, color="#007189", linewidth=0.55)
    for p in peaks:
        ax.axvline(p / rate, color="#dc6333", alpha=0.6)
    ax.set(
        title="CricVision AI  |  Audio spikes · contact unconfirmed",
        xlabel="Seconds from first audio sample",
        ylabel="Filtered amplitude",
    )
    png = out / "audio_waveform.png"
    fig.savefig(png, dpi=140)
    data = dict(
        audio_available=True,
        audio_file=audio_path.name,
        sample_rate=rate,
        audio_start_relative_to_video_sec=offset,
        audio_spike_detected=bool(events),
        spikes=events,
        contact_status="Inconclusive",
        edge_type="Undetermined",
        confidence=None,
        synchronization_verified=False,
    )
    js = out / "edge_results.json"
    js.write_text(json.dumps(data, indent=2))
    return str(js), str(png)
