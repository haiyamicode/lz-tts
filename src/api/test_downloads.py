"""What a caller points us at is fetched in chunks, to a file or to bytes, and never past its size."""

from __future__ import annotations

import asyncio
import contextlib
import socket
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpcore
import httpx
import pytest

from . import downloads
from .downloads import (
    DownloadError,
    _PublicOnlyBackend,
    _refuse_private_hop,
    fetch_bytes,
    fetch_to_file,
    public_address,
)

SAMPLE = b"sample audio" * 1000


@pytest.fixture(name="local")
def _local(monkeypatch):
    """The origin below is on loopback, which a real fetch refuses (see the private-address tests)."""
    monkeypatch.setenv("LZAI_ALLOW_PRIVATE_URLS", "1")


@pytest.fixture(name="origin")
def _origin():
    """A server that answers /sample with the clip, /huge with far more, /empty with nothing, and /ua with
    the User-Agent it was asked with."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802  (BaseHTTPRequestHandler's name)
            body = {
                "/sample": SAMPLE,
                "/empty": b"",
                "/ua": self.headers.get("User-Agent", "").encode(),
            }.get(self.path)
            self.send_response(200)
            if body is None:
                # Chunked and endless: a cap that only reads Content-Length would never see this.
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                # The client hangs up as soon as it has read enough; that is not ours to mind.
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    for _ in range(512):  # several MB, past any cap these tests set
                        self.wfile.write(b"%x\r\n" % len(SAMPLE) + SAMPLE + b"\r\n")
                    self.wfile.write(b"0\r\n\r\n")
                return
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def test_a_file_is_fetched_to_where_it_is_read_from(local, origin, tmp_path):
    dest = tmp_path / "nested" / "sample.mp3"
    result = asyncio.run(fetch_to_file(f"{origin}/sample", dest, 1 << 20, url_name="reference_url"))

    assert result == dest
    assert dest.read_bytes() == SAMPLE


def test_a_fetch_says_who_it_is(local, origin):
    # Wikimedia answers httpx's default User-Agent with a 403.
    assert asyncio.run(fetch_bytes(f"{origin}/ua", 1 << 10)) == downloads.USER_AGENT.encode()


def test_a_file_past_its_size_is_refused_without_being_kept(local, origin, tmp_path):
    dest = tmp_path / "sample.mp3"

    with pytest.raises(DownloadError, match="larger than 1 MB"):
        asyncio.run(fetch_to_file(f"{origin}/huge", dest, 1 << 20, url_name="reference_url"))
    # Half a sample left in a cache would be served as the whole one.
    assert not dest.exists()


def test_bytes_are_fetched_for_the_step_that_reads_bytes(local, origin):
    assert asyncio.run(fetch_bytes(f"{origin}/sample", 1 << 20)) == SAMPLE


def test_bytes_past_the_size_stop_at_the_chunk_that_passed_it(local, origin):
    with pytest.raises(DownloadError, match="larger than 1 MB"):
        asyncio.run(fetch_bytes(f"{origin}/huge", 1 << 20))


def test_an_empty_answer_is_the_callers_bad_url(local, origin, tmp_path):
    with pytest.raises(DownloadError, match="empty"):
        asyncio.run(fetch_bytes(f"{origin}/empty", 1 << 20))
    with pytest.raises(DownloadError, match="empty"):
        asyncio.run(fetch_to_file(f"{origin}/empty", tmp_path / "empty.mp3", 1 << 20))


@pytest.fixture(name="unsteady")
def _unsteady(monkeypatch):
    """An origin that stalls the first GET of /stall past the client's timeout, answers /down with 503
    every time and /gone with 404, and counts the GETs each path got."""
    monkeypatch.setattr(downloads, "RETRY_PAUSE_SECONDS", 0.0)
    hits: Counter[str] = Counter()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802  (BaseHTTPRequestHandler's name)
            hits[self.path] += 1
            if self.path == "/stall" and hits[self.path] == 1:
                time.sleep(1.0)  # past the 0.3 s the tests fetch with
            status = {"/down": 503, "/gone": 404}.get(self.path, 200)
            with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                self.send_response(status)
                self.send_header("Content-Length", str(len(SAMPLE)))
                self.end_headers()
                self.wfile.write(SAMPLE)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", hits
    server.shutdown()


def test_a_stalled_fetch_is_tried_once_more(local, unsteady, tmp_path):
    origin, hits = unsteady
    assert asyncio.run(fetch_bytes(f"{origin}/stall", 1 << 20, timeout_seconds=0.3)) == SAMPLE
    assert hits["/stall"] == 2
    dest = tmp_path / "sample.mp3"
    hits.clear()
    assert asyncio.run(fetch_to_file(f"{origin}/stall", dest, 1 << 20, timeout_seconds=0.3)) == dest
    assert dest.read_bytes() == SAMPLE
    assert hits["/stall"] == 2


def test_an_origin_down_twice_fails_retryable_and_says_why(local, unsteady, tmp_path):
    origin, hits = unsteady
    with pytest.raises(DownloadError, match=r"reference_url could not be fetched \(tried twice\): HTTPStatusError") as caught:
        asyncio.run(fetch_bytes(f"{origin}/down", 1 << 20, url_name="reference_url"))
    assert caught.value.status_code == 503
    assert hits["/down"] == 2
    with pytest.raises(DownloadError) as caught:
        asyncio.run(fetch_to_file(f"{origin}/down", tmp_path / "x.mp3", 1 << 20))
    assert caught.value.status_code == 503
    assert not (tmp_path / "x.mp3").exists()


def test_a_timeout_names_itself(local, monkeypatch):
    # httpx's timeouts stringify to "": the message once read "reference_url could not be fetched: ".
    class Silent(threading.Thread):
        def run(self):
            conn, _ = self.sock.accept()
            time.sleep(2.0)
            conn.close()

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    silent = Silent(daemon=True)
    silent.sock = listener
    silent.start()
    monkeypatch.setattr(downloads, "RETRY_PAUSE_SECONDS", 0.0)
    with pytest.raises(DownloadError, match=r"\(tried twice\): ReadTimeout") as caught:
        asyncio.run(fetch_bytes(f"http://127.0.0.1:{listener.getsockname()[1]}/x", 1 << 20,
                                url_name="reference_url", timeout_seconds=0.2))
    assert caught.value.status_code == 503
    listener.close()


def test_a_url_the_origin_refuses_is_not_retried(local, unsteady):
    origin, hits = unsteady
    with pytest.raises(DownloadError, match="404") as caught:
        asyncio.run(fetch_bytes(f"{origin}/gone", 1 << 20))
    assert caught.value.status_code == 400
    assert hits["/gone"] == 1


def test_only_public_addresses_count_as_public():
    for address in ["127.0.0.1", "10.0.0.2", "192.168.1.20", "172.17.0.1", "100.64.0.3", "169.254.169.254",
                    "0.0.0.0", "192.0.2.1", "224.0.0.1", "::1", "fe80::1%eth0", "fd00::1", "::ffff:127.0.0.1",
                    "::ffff:192.168.1.20"]:
        assert not public_address(address), address
    for address in ["8.8.8.8", "1.1.1.1", "2606:4700:4700::1111", "::ffff:8.8.8.8"]:
        assert public_address(address), address


def test_a_url_on_this_machine_or_the_lan_is_refused(origin, tmp_path):
    with pytest.raises(DownloadError, match="not a public address") as caught:
        asyncio.run(fetch_bytes(f"{origin}/sample", 1 << 20, url_name="audio_url"))
    # Refused, not failed: no second try, and no Taskflow retry.
    assert caught.value.status_code == 400 and "tried twice" not in str(caught.value)
    with pytest.raises(DownloadError, match="not a public address"):
        asyncio.run(fetch_to_file(f"{origin}/sample", tmp_path / "x.mp3", 1 << 20))
    with pytest.raises(DownloadError, match="not a public address"):
        asyncio.run(fetch_bytes("http://localhost:1/x", 1 << 20))
    assert not (tmp_path / "x.mp3").exists()


def test_every_redirect_hop_is_checked_before_it_is_sent():
    # The hook httpx runs on each hop, the first and every Location after it.
    with pytest.raises(httpx.ConnectError, match="not a public address"):
        asyncio.run(_refuse_private_hop(httpx.Request("GET", "http://169.254.169.254/latest/meta-data/")))


def test_a_direct_connection_is_refused_at_connect_time(origin):
    # Whatever got past the hop check, the socket itself never opens to a private address.
    port = int(origin.rsplit(":", 1)[1])
    backend = _PublicOnlyBackend(httpcore.AnyIOBackend())
    with pytest.raises(httpcore.ConnectError, match="not a public address"):
        asyncio.run(backend.connect_tcp("127.0.0.1", port))


def test_our_cdn_is_tried_three_more_times_five_seconds_apart(local, unsteady, monkeypatch):
    origin, hits = unsteady
    monkeypatch.setattr(downloads, "OWN_CDN_HOSTS", frozenset({"127.0.0.1"}))
    pauses: list[float] = []

    async def no_sleep(seconds):
        pauses.append(seconds)

    monkeypatch.setattr(downloads.asyncio, "sleep", no_sleep)
    with pytest.raises(DownloadError, match=r"\(tried 4 times\): HTTPStatusError") as caught:
        asyncio.run(fetch_bytes(f"{origin}/down", 1 << 20, url_name="reference_url"))
    assert caught.value.status_code == 503
    assert hits["/down"] == 4
    assert pauses == [5.0, 5.0, 5.0]
    hits.clear()
    with pytest.raises(DownloadError, match="404"):
        asyncio.run(fetch_bytes(f"{origin}/gone", 1 << 20))
    assert hits["/gone"] == 1


def test_only_our_cdn_hosts_get_the_extra_tries():
    assert downloads._tries("https://cdn.lazybird.app/users/a/b.mp3") == (4, 5.0)
    assert downloads._tries("https://CDN.lazybird.app/x") == (4, 5.0)
    assert downloads._tries("https://lzb-studio.b-cdn.net/x") == (4, 5.0)
    assert downloads._tries("https://cdn.lazybird.app.evil.example/x") == (2, downloads.RETRY_PAUSE_SECONDS)
    assert downloads._tries("https://example.com/x") == (2, downloads.RETRY_PAUSE_SECONDS)
