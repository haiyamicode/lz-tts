"""Stretches of a remote recording, read by range (media_stream)."""

from __future__ import annotations

import asyncio
import http.server
import re
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from src.api import media_stream
from src.api.media_stream import SAMPLE_RATE, RemoteMedia, boundary_cut, decode_window, quietest_sample

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

SECONDS = 120


@pytest.fixture(scope="module")
def recording(tmp_path_factory) -> Path:
    """Two minutes of tone, silent for 0.5 s at every 10 s mark from 9.5 s: where the cuts belong."""
    path = tmp_path_factory.mktemp("rec") / "talk.mp3"
    volume = "if(lt(mod(t,10),9.5),1,0)"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=300:duration={SECONDS}",
            "-af", f"volume='{volume}':eval=frame", "-ac", "1", "-ar", "44100", "-b:a", "128k", str(path),
        ],
        check=True,
    )
    return path


class _Handler(http.server.BaseHTTPRequestHandler):
    path_on_disk: Path
    ranges = True
    served = 0

    def do_GET(self):  # noqa: N802
        body = self.path_on_disk.read_bytes()
        match = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if self.ranges and match:
            start = int(match.group(1))
            end = min(int(match.group(2) or len(body) - 1), len(body) - 1)
            if start >= len(body):
                self.send_response(416)
                self.end_headers()
                return
            part = body[start : end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(body)}")
        else:
            part = body
            self.send_response(200)
        self.send_header("Content-Length", str(len(part)))
        self.end_headers()
        type(self).served += len(part)
        try:
            self.wfile.write(part)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def _serve(recording: Path, ranges: bool):
    handler = type("H", (_Handler,), {"path_on_disk": recording, "ranges": ranges, "served": 0})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, handler, f"http://127.0.0.1:{server.server_address[1]}/talk.mp3"


def _read(url: str, work):
    async def main():
        media = RemoteMedia(url, "audio_url", asyncio.get_running_loop())
        try:
            return await asyncio.to_thread(work, media), media.fetched
        finally:
            await asyncio.to_thread(media.close)

    return asyncio.run(main())


@pytest.fixture(autouse=True)
def _private_ok(monkeypatch):
    monkeypatch.setenv("LZAI_ALLOW_PRIVATE_URLS", "1")
    monkeypatch.setattr(media_stream, "BLOCK_BYTES", 64 * 1024)


@pytest.mark.parametrize("ranges", [True, False])
def test_a_window_is_the_seconds_asked_for(recording, ranges):
    server, _, url = _serve(recording, ranges)
    try:
        audio, _ = _read(url, lambda media: decode_window(media, 30.0, 40.0))
        whole, _ = _read(url, lambda media: decode_window(media, 0.0, None))
    finally:
        server.shutdown()
    assert len(audio) == 10 * SAMPLE_RATE
    assert abs(len(whole) / SAMPLE_RATE - SECONDS) < 0.1
    # The silence at 39.5-40 s is at the window's end, where it is in the whole recording.
    assert np.abs(audio[-SAMPLE_RATE // 4 :]).max() < 0.01
    assert np.abs(audio[: SAMPLE_RATE]).max() > 0.1


def test_with_ranges_a_late_window_fetches_little_of_the_file(recording):
    server, _, url = _serve(recording, True)
    try:
        _, fetched = _read(url, lambda media: decode_window(media, 100.0, 105.0))
    finally:
        server.shutdown()
    assert fetched < recording.stat().st_size / 3


def test_without_ranges_nothing_past_the_window_is_fetched(recording):
    server, handler, url = _serve(recording, False)
    try:
        _, fetched = _read(url, lambda media: decode_window(media, 10.0, 20.0))
    finally:
        server.shutdown()
    assert fetched < recording.stat().st_size * 0.6


def test_both_sides_of_a_boundary_cut_at_the_same_sample_in_its_silence(recording):
    server, _, url = _serve(recording, True)
    try:
        before, _ = _read(url, lambda media: boundary_cut(media, 62.0, 8.0))
        after, _ = _read(url, lambda media: (decode_window(media, 0, 5), boundary_cut(media, 62.0, 8.0))[1])
        past, _ = _read(url, lambda media: boundary_cut(media, SECONDS + 30.0, 8.0))
    finally:
        server.shutdown()
    assert before == after
    assert 59.5 <= before <= 60.0
    assert past is None


def test_the_quietest_moment_is_the_later_of_equals():
    audio = np.ones(SAMPLE_RATE * 4, dtype=np.float32)
    audio[SAMPLE_RATE : SAMPLE_RATE + 8000] = 0
    audio[3 * SAMPLE_RATE : 3 * SAMPLE_RATE + 8000] = 0
    cut = quietest_sample(audio) / SAMPLE_RATE
    assert 3.0 <= cut <= 3.5


def test_a_recording_that_starts_late_reads_from_zero(tmp_path):
    # A 22.05 kHz MP3 starts at 0.050113 s (the encoder delay), just past the 0.05 s a window may
    # start late by. Reading it from 0 used to fail every way it was tried (AssertionError in
    # decode_window): a LibriVox audiobook chapter, 64 kbps, could not be transcribed at all.
    path = tmp_path / "late.mp3"
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=300:duration=20",
            "-ac", "1", "-ar", "22050", "-b:a", "64k", str(path),
        ],
        check=True,
    )
    server, _, url = _serve(path, True)
    try:
        head, _ = _read(url, lambda media: decode_window(media, 0.0, 5.0))
        whole, _ = _read(url, lambda media: decode_window(media, 0.0, None))
        later, _ = _read(url, lambda media: decode_window(media, 10.0, 15.0))
    finally:
        server.shutdown()
    assert len(head) == 5 * SAMPLE_RATE
    assert abs(len(whole) / SAMPLE_RATE - 20) < 0.1
    assert len(later) == 5 * SAMPLE_RATE
    # The time before the recording starts is silence, and the tone is where it is on its clock.
    assert np.abs(head[: SAMPLE_RATE // 40]).max() < 0.01
    assert np.abs(head[SAMPLE_RATE // 10 :]).max() > 0.1
