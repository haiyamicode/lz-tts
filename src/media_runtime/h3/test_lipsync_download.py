"""A media job's input URL: one more try when the network or the origin failed, none when the URL is the problem."""

from __future__ import annotations

import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from h3 import lipsync

BODY = b"input bytes" * 1000


@pytest.fixture(name="origin")
def _origin(monkeypatch):
    """Loopback origin: /drop hangs up on its first GET then serves, /down is always 503, /gone is 404."""
    monkeypatch.setenv("LZAI_ALLOW_PRIVATE_URLS", "1")
    monkeypatch.setattr(lipsync, "INPUT_RETRY_PAUSE_SECONDS", 0.0)
    hits: Counter[str] = Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802  (BaseHTTPRequestHandler's name)
            hits[self.path] += 1
            if self.path == "/drop" and hits[self.path] == 1:
                self.close_connection = True
                return  # no status line: the client sees the connection dropped
            self.send_response({"/down": 503, "/gone": 404}.get(self.path, 200))
            self.send_header("Content-Length", str(len(BODY)))
            self.end_headers()
            self.wfile.write(BODY)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", hits
    server.shutdown()


def test_a_dropped_download_is_tried_once_more(origin, tmp_path):
    base, hits = origin
    path = lipsync._download_url("job", f"{base}/drop", tmp_path / "in.png", input_name="image_url")
    assert path.read_bytes() == BODY
    assert hits["/drop"] == 2


def test_an_origin_down_twice_fails_and_says_why(origin, tmp_path):
    base, hits = origin
    with pytest.raises(ValueError, match=r"image_url could not be fetched \(tried twice\): HTTPError: HTTP Error 503"):
        lipsync._download_url("job", f"{base}/down", tmp_path / "in.png", input_name="image_url")
    assert hits["/down"] == 2
    assert not (tmp_path / "in.png").exists()


def test_a_url_the_origin_refuses_is_not_retried(origin, tmp_path):
    base, hits = origin
    with pytest.raises(ValueError, match="404"):
        lipsync._download_url("job", f"{base}/gone", tmp_path / "in.png", input_name="image_url")
    assert hits["/gone"] == 1


def test_a_private_address_is_refused_once(monkeypatch, tmp_path):
    monkeypatch.delenv("LZAI_ALLOW_PRIVATE_URLS", raising=False)
    with pytest.raises(ValueError, match="not a public address") as caught:
        lipsync._download_url("job", "http://127.0.0.1:9/x", tmp_path / "in.png", input_name="image_url")
    assert "tried twice" not in str(caught.value)


def test_an_input_on_our_cdn_is_tried_three_more_times(origin, tmp_path, monkeypatch):
    base, hits = origin
    monkeypatch.setattr(lipsync.public_urls, "OWN_CDN_HOSTS", frozenset({"127.0.0.1"}))
    pauses: list[float] = []
    monkeypatch.setattr(lipsync.time, "sleep", pauses.append)
    with pytest.raises(ValueError, match=r"image_url could not be fetched \(tried 4 times\)"):
        lipsync._download_url("job", f"{base}/down", tmp_path / "in.png", input_name="image_url")
    assert hits["/down"] == 4
    assert pauses == [5.0, 5.0, 5.0]
