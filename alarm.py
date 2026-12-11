"""Offline audio alarm generator and asynchronous player.

Generates a local dual-tone warning beep WAV file using Python's built-in
``wave``, ``math``, and ``struct`` modules so the system requires zero external
audio downloads or internet access.
"""

from __future__ import annotations

import math
import os
import struct
import threading
import time
import wave
from pathlib import Path
from typing import Optional

try:
    import winsound
except ImportError:  # Non-Windows fallback
    winsound = None  # type: ignore[assignment]


DEFAULT_ALARM_PATH = Path(__file__).resolve().parent / "assets" / "drowsiness_alarm.wav"


def generate_alarm_wav(
    output_path: Path | str = DEFAULT_ALARM_PATH,
    sample_rate: int = 44100,
    duration_seconds: float = 1.2,
    freq_primary: float = 880.0,
    freq_secondary: float = 1174.66,
    amplitude: float = 0.65,
) -> Path:
    """Create a pulsing dual-tone alarm WAV file on disk.

    Args:
        output_path: Destination path for the generated ``.wav`` file.
        sample_rate: Audio sample rate in Hz.
        duration_seconds: Total duration of the alarm clip in seconds.
        freq_primary: First beep frequency in Hz (A5).
        freq_secondary: Second beep frequency in Hz (D6).
        amplitude: Normalized peak amplitude in ``(0.0, 1.0]``.

    Returns:
        Resolved ``Path`` to the generated WAV file.
    """
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    total_frames = int(sample_rate * duration_seconds)
    max_int16 = 32767
    fade_samples = int(0.01 * sample_rate)

    frames = bytearray()
    for i in range(total_frames):
        t = i / sample_rate
        # Alternate tones in 0.20s pulses with brief 0.05s gaps for urgency.
        cycle_pos = t % 0.30
        if cycle_pos < 0.12:
            freq = freq_primary
            gate = 1.0
        elif cycle_pos < 0.24:
            freq = freq_secondary
            gate = 1.0
        else:
            freq = freq_primary
            gate = 0.0

        # Smooth edge envelope to prevent speaker clicks.
        env = 1.0
        if i < fade_samples:
            env = i / max(1, fade_samples)
        elif i > total_frames - fade_samples:
            env = (total_frames - i) / max(1, fade_samples)

        sample_val = amplitude * gate * env * math.sin(2.0 * math.pi * freq * t)
        pcm = int(max(-max_int16, min(max_int16, sample_val * max_int16)))
        frames.extend(struct.pack("<h", pcm))

    with wave.open(str(target), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # 16-bit PCM
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(bytes(frames))

    return target


class OfflineAlarmPlayer:
    """Thread-safe, cooldown-controlled asynchronous WAV alarm player."""

    def __init__(
        self,
        wav_path: Path | str = DEFAULT_ALARM_PATH,
        cooldown_seconds: float = 1.4,
    ) -> None:
        self.wav_path = Path(wav_path)
        self.cooldown_seconds = cooldown_seconds
        self._last_played: float = 0.0
        self._lock = threading.Lock()
        self.ensure_wav_exists()

    def ensure_wav_exists(self) -> Path:
        """Generate the alarm WAV file if it does not already exist."""
        if not self.wav_path.exists() or self.wav_path.stat().st_size == 0:
            generate_alarm_wav(self.wav_path)
        return self.wav_path

    def play_async(self) -> bool:
        """Trigger asynchronous alarm playback if the cooldown has elapsed.

        Returns:
            ``True`` if playback was started, ``False`` if suppressed by cooldown.
        """
        now = time.monotonic()
        with self._lock:
            if now - self._last_played < self.cooldown_seconds:
                return False
            self._last_played = now

        self.ensure_wav_exists()
        if winsound is not None and os.name == "nt":
            winsound.PlaySound(
                str(self.wav_path),
                winsound.SND_FILENAME | winsound.SND_ASYNC,
            )
            return True

        return False

    def stop(self) -> None:
        """Stop any currently playing asynchronous Windows alarm sound."""
        if winsound is not None and os.name == "nt":
            winsound.PlaySound(None, winsound.SND_PURGE)


if __name__ == "__main__":
    generated = generate_alarm_wav()
    print(f"Generated offline alarm WAV at: {generated} ({generated.stat().st_size} bytes)")
