"""voice-enhance takes a raw recording of any size the app accepts and keeps its first two minutes."""

from __future__ import annotations

import asyncio
import subprocess
import threading
from functools import partial
from pathlib import Path
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import pytest

from .downloads import MAX_REFERENCE_BYTES, MAX_VOICE_SAMPLE_BYTES, DownloadError
from .voice_enhance import MAX_SAMPLE_SECONDS, VoiceEnhancer, fetch_sample


@pytest.fixture(name="served")
def _served(tmp_path, monkeypatch):
    """A directory served over HTTP on loopback (which only this switch lets a fetch reach)."""
    monkeypatch.setenv("LZAI_ALLOW_PRIVATE_URLS", "1")
    root = tmp_path / "origin"
    root.mkdir()
    handler = partial(SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *args: None
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def _duration(path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        capture_output=True, check=True, text=True,
    )
    return float(out.stdout)


def test_a_sample_past_the_reference_cap_is_enhanced_to_its_first_two_minutes(served, tmp_path):
    root, origin = served
    # Four minutes of 48 kHz stereo PCM: ~46 MB, the size of a long phone recording (prod 2026-12-03: 47.5 MB m4a).
    raw = root / "long.wav"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=240",
         "-ac", "2", "-c:a", "pcm_s16le", str(raw), "-y"],
        check=True,
    )
    assert MAX_REFERENCE_BYTES < raw.stat().st_size < MAX_VOICE_SAMPLE_BYTES

    enhancer = VoiceEnhancer(tmp_path / "work")
    with enhancer.workspace() as workspace:
        sample = asyncio.run(fetch_sample(f"{origin}/long.wav", Path(workspace) / "sample_raw.input"))
        audio = enhancer.enhance(sample)

    out = tmp_path / "enhanced.mp3"
    out.write_bytes(audio)
    assert _duration(out) == pytest.approx(MAX_SAMPLE_SECONDS, abs=0.5)


def test_a_sample_past_what_the_app_accepts_is_refused(served, tmp_path):
    root, origin = served
    with (root / "huge.bin").open("wb") as handle:
        handle.truncate(MAX_VOICE_SAMPLE_BYTES + 1)  # sparse: no 100 MB written to disk
    dest = tmp_path / "sample_raw.input"

    with pytest.raises(DownloadError, match="larger than 100 MB"):
        asyncio.run(fetch_sample(f"{origin}/huge.bin", dest))
    assert not dest.exists()
