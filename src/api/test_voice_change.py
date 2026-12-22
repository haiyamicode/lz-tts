from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest
import soundfile as sf
from pydantic import ValidationError

from ..taskflow_worker import served_task_types
from . import voice_change
from .media import MusicRevoiceRequest
from .voice_change import VoiceChangeInputError, decode_song, decode_speech


def _clip(path, seconds, *args):
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=440:duration={seconds}", *args, str(path)], check=True
    )
    return path


def test_any_recording_is_decoded(tmp_path):
    clip = _clip(tmp_path / "clip.m4a", 2, "-c:a", "aac")
    assert len(decode_speech(clip, 22050)) / 22050 == pytest.approx(2, abs=0.1)
    song = sf.info(str(decode_song(clip, tmp_path / "song.wav")))
    assert (song.samplerate, song.channels, song.subtype) == (44100, 2, "PCM_16")
    assert song.duration == pytest.approx(2, abs=0.1)


def test_a_recording_over_the_limit_or_without_sound_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(voice_change, "MAX_VOICE_CHANGE_SECONDS", 2)
    clip = _clip(tmp_path / "long.wav", 5)
    with pytest.raises(VoiceChangeInputError, match="longer than 2 seconds"):
        decode_speech(clip, 22050)
    with pytest.raises(VoiceChangeInputError, match="longer than 2 seconds"):
        decode_song(clip, tmp_path / "song.wav")
    page = tmp_path / "page.html"
    page.write_text("<html></html>")
    with pytest.raises(VoiceChangeInputError, match="no audio"):
        decode_speech(page, 22050)


def test_a_revoice_takes_one_song():
    MusicRevoiceRequest(stage="revoice", song_url="https://x/song.mp3", reference_url="https://x/voice.mp3")
    MusicRevoiceRequest(stage="revoice", song_path="/tmp/song.wav", reference_url="https://x/voice.mp3")
    with pytest.raises(ValidationError):
        MusicRevoiceRequest(stage="revoice", reference_url="https://x/voice.mp3")


def test_only_a_worker_with_seed_vc_serves_it():
    def served(seed_vc):
        on = SimpleNamespace(enabled=True)
        media = SimpleNamespace(music=True, videogen=True, lipsync=True, imagegen=True, separation=True)
        engines = SimpleNamespace(voxcpm=True, pipertts=True, seed_vc=seed_vc)
        return served_task_types(SimpleNamespace(media=media, transcribe=on, diarize=on, engines=engines))

    assert "voice-change" in served(True)
    assert "voice-change" not in served(False)
