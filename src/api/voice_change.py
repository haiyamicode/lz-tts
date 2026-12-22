"""The voice changer: a recording said again in another voice, its words, timing and delivery kept.

``voice-change`` is speech, on the speech worker's Seed-VC. A song goes through ``generate-music``'s
``revoice`` step instead (:class:`~.media.MusicRevoiceRequest` with ``song_url``), which keeps the backing.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field

#: The longest recording one job changes.
MAX_VOICE_CHANGE_SECONDS = 300
#: What is decoded past it, so a file a hair over its stated length still runs.
_SLACK_SECONDS = 1


class VoiceChangeInputError(ValueError):
    """The recording can't be used; the caller's to fix."""


class VoiceChangeRequest(BaseModel):
    model_config = {"extra": "forbid"}

    audio_url: str = Field(min_length=1, description="The recording: audio, or a video's sound")
    reference_url: str = Field(min_length=1, description="A clip of the voice it comes out in")


def _ffmpeg(source: Path, *args: str) -> bytes:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", str(source), "-map", "0:a:0", "-vn",
         "-t", str(MAX_VOICE_CHANGE_SECONDS + _SLACK_SECONDS + 1), *args],
        capture_output=True, check=False,
    )
    if result.returncode:
        raise VoiceChangeInputError("audio_url has no audio we can read")
    return result.stdout


def _check_length(seconds: float) -> None:
    if seconds < 0.1:
        raise VoiceChangeInputError("audio_url has no audio we can read")
    if seconds > MAX_VOICE_CHANGE_SECONDS + _SLACK_SECONDS:
        raise VoiceChangeInputError(f"The recording is longer than {MAX_VOICE_CHANGE_SECONDS} seconds")


def decode_speech(source: Path, sample_rate: int) -> np.ndarray:
    """The recording as mono float samples at ``sample_rate``."""
    audio = np.frombuffer(_ffmpeg(source, "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"), dtype=np.float32)
    _check_length(len(audio) / sample_rate)
    return audio.copy()


def decode_song(source: Path, dest: Path) -> Path:
    """The recording as the 44.1 kHz stereo WAV the song pipeline reads, whatever it came as."""
    _ffmpeg(source, "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", "-f", "wav", "-y", str(dest))
    _check_length(max(0, dest.stat().st_size - 44) / (44100 * 4))
    return dest
