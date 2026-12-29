"""Reading a stretch of a remote recording without fetching the rest of it.

A transcript of a two-hour podcast is read a few minutes at a time, each stretch its own task, so
no task holds the whole recording: :class:`RemoteMedia` is the recording as a seekable file whose
reads are HTTP range requests (through the guarded client in :mod:`src.api.downloads`, so only
public addresses are reached), and :func:`decode_window` decodes the seconds asked for to the
16 kHz mono float32 the speech models read. The decoder seeks the way it seeks a local file: what
it reads is the container's index and the frames of the window, not the bytes before them.

A host that ignores ``Range`` is still read, from the start: a forward seek reads on and drops what
it passes, a backward one starts again. Nothing past the window is fetched either way.

A stretch's edges are cut where it is quietest (:func:`boundary_cut`): the cut of a boundary is
worked out from the same few seconds decoded the same way, so the stretch before it and the one
after it, each its own task, cut at exactly the same sample, and no word is read twice or lost.
"""

from __future__ import annotations

import asyncio
import io
import re
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import httpx
import numpy as np

from .downloads import DEFAULT_TIMEOUT_SECONDS, DownloadError, _client, _fetch_with_retry

SAMPLE_RATE = 16000
#: Bytes asked for in one range request, and how many of them are kept for the decoder's re-reads.
BLOCK_BYTES = 1024 * 1024
CACHED_BLOCKS = 16
#: Loudness is measured over this long a frame, this often, and a cut lands on the quietest
#: stretch of ``QUIET_SPAN_SECONDS``: a breath between sentences, not a gap inside a word.
FRAME_SECONDS = 0.025
HOP_SECONDS = 0.01
QUIET_SPAN_SECONDS = 0.3
#: How far before a window its decoding starts, tried in turn (decode_window).
SEEK_PREROLLS_SECONDS = (2.0, 30.0, 300.0)

_T = TypeVar("_T")
_CONTENT_RANGE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


class RemoteMedia(io.RawIOBase):
    """A URL as a read-only, seekable file, read in blocks by range request (module docstring).

    Its reads come from the decoder, on a thread; each fetch runs on ``loop``, the event loop the
    request is handled on, as a coroutine on the guarded client.
    """

    def __init__(self, url: str, url_name: str, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__()
        self.url = url
        self.url_name = url_name
        self._loop = loop
        self._client: httpx.AsyncClient | None = None
        self._position = 0
        self._size: int | None = None
        self._ranged: bool | None = None
        self._blocks: OrderedDict[int, bytes] = OrderedDict()
        # A host without ranges: the one response read on from the start, and how far it has got.
        self._stream: Any = None
        self._stream_iter: Any = None
        self._stream_at = 0
        self._stream_buffer = b""
        #: Bytes fetched, for the tests and the logs: a window should never cost the whole file.
        self.fetched = 0

    # --- the file ---

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            size = self.size()
            if size is None:
                raise OSError("the recording's size is unknown")
            position = size + offset
        else:
            raise OSError(f"unsupported whence {whence}")
        self._position = max(0, position)
        return self._position

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = max(0, (self.size() or self._position + BLOCK_BYTES) - self._position)
        if size == 0:
            return b""
        if self._ranged is None:
            self._run(self._probe())
        data = self._read_ranged(size) if self._ranged else self._run(self._read_stream(size))
        self._position += len(data)
        return data

    def size(self) -> int | None:
        if self._ranged is None:
            self._run(self._probe())
        return self._size

    def close(self) -> None:
        if not self.closed:
            try:
                self._run(self._close())
            finally:
                super().close()

    # --- fetching ---

    def _run(self, coroutine: Awaitable[_T]) -> _T:
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result()  # type: ignore[arg-type]

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = _client(DEFAULT_TIMEOUT_SECONDS)
        return self._client

    async def _fetch(self, fetch: Callable[[], Awaitable[_T]]) -> _T:
        try:
            return await _fetch_with_retry(self.url_name, self.url, fetch)
        except DownloadError:
            raise

    async def _probe(self) -> None:
        """Asks for the first block by range: the answer says whether ranges work, and the size."""

        async def fetch() -> tuple[bool, int | None, bytes]:
            response = await self._http().get(self.url, headers={"Range": f"bytes=0-{BLOCK_BYTES - 1}"})
            if response.status_code == 416:
                return True, 0, b""
            response.raise_for_status()
            if response.status_code == 206:
                match = _CONTENT_RANGE.match(response.headers.get("content-range", ""))
                total = int(match.group(3)) if match and match.group(3) != "*" else None
                return True, total, response.content
            return False, None, b""

        ranged, size, first = await self._fetch(fetch)
        self._ranged = ranged
        if ranged:
            self._size = size
            self.fetched += len(first)
            self._keep(0, first)
        else:
            await self._open_stream()

    def _keep(self, index: int, block: bytes) -> None:
        self._blocks[index] = block
        self._blocks.move_to_end(index)
        while len(self._blocks) > CACHED_BLOCKS:
            self._blocks.popitem(last=False)

    def _read_ranged(self, size: int) -> bytes:
        end = self._position + size
        if self._size is not None:
            end = min(end, self._size)
        parts: list[bytes] = []
        at = self._position
        while at < end:
            index = at // BLOCK_BYTES
            block = self._blocks.get(index)
            if block is None:
                block = self._run(self._fetch_block(index))
                self._keep(index, block)
            else:
                self._blocks.move_to_end(index)
            offset = at - index * BLOCK_BYTES
            piece = block[offset : offset + (end - at)]
            if not piece:
                break
            parts.append(piece)
            at += len(piece)
            if len(block) < BLOCK_BYTES and offset + len(piece) >= len(block):
                break
        return b"".join(parts)

    async def _fetch_block(self, index: int) -> bytes:
        start = index * BLOCK_BYTES

        async def fetch() -> bytes:
            response = await self._http().get(
                self.url, headers={"Range": f"bytes={start}-{start + BLOCK_BYTES - 1}"}
            )
            if response.status_code == 416:
                return b""
            response.raise_for_status()
            if response.status_code != 206:
                raise DownloadError(f"{self.url_name} stopped answering byte ranges")
            return response.content

        block = await self._fetch(fetch)
        self.fetched += len(block)
        return block

    async def _open_stream(self) -> None:
        await self._close_stream()

        async def fetch() -> Any:
            stream = self._http().stream("GET", self.url)
            response = await stream.__aenter__()
            try:
                response.raise_for_status()
            except BaseException:
                await stream.__aexit__(None, None, None)
                raise
            return stream, response

        self._stream, response = await self._fetch(fetch)
        length = response.headers.get("content-length")
        self._size = int(length) if length and length.isdigit() else None
        self._stream_iter = response.aiter_bytes(BLOCK_BYTES)
        self._stream_at = 0
        self._stream_buffer = b""

    async def _read_stream(self, size: int) -> bytes:
        if self._position < self._stream_at:
            # Backwards: from the start again.
            await self._open_stream()
        while self._stream_at + len(self._stream_buffer) < self._position + size:
            try:
                chunk = await self._stream_iter.__anext__()
            except StopAsyncIteration:
                break
            self.fetched += len(chunk)
            self._stream_buffer += chunk
            # What lies wholly before the position is not read again unless the decoder seeks back.
            drop = max(0, min(self._position, self._stream_at + len(self._stream_buffer)) - self._stream_at)
            if drop > 4 * BLOCK_BYTES:
                self._stream_buffer = self._stream_buffer[drop:]
                self._stream_at += drop
        offset = self._position - self._stream_at
        return self._stream_buffer[offset : offset + size]

    async def _close_stream(self) -> None:
        if self._stream is not None:
            stream, self._stream = self._stream, None
            await stream.__aexit__(None, None, None)

    async def _close(self) -> None:
        await self._close_stream()
        if self._client is not None:
            client, self._client = self._client, None
            await client.aclose()


class UndecodableMedia(ValueError):
    """The recording has no audio the decoder can read."""


def decode_window(media: RemoteMedia, start: float, end: float | None) -> np.ndarray:
    """The recording from ``start`` to ``end`` seconds (``None``: its end) as 16 kHz mono float32.

    Seeks to a frame before ``start`` and trims to the sample; decoding stops once ``end`` is
    passed, so nothing after it is fetched. A seek that landed past ``start`` (a variable-bitrate
    file without an index) is made again from further back, and at last from the beginning.
    """
    for preroll in SEEK_PREROLLS_SECONDS:
        audio = _decode_window(media, start, end, preroll)
        if audio is not None:
            return audio
    audio = _decode_window(media, start, end, None)
    assert audio is not None
    return audio


def _decode_window(media: RemoteMedia, start: float, end: float | None, preroll: float | None) -> np.ndarray | None:
    import av

    media.seek(0)
    try:
        # fastseek: an MP3 without an index seeks by its bitrate, straight to the byte, instead of
        # reading every frame before the window to find it.
        container = av.open(media, mode="r", options={"fflags": "fastseek"})
    except (av.FFmpegError, OSError) as exc:
        raise UndecodableMedia(f"Undecodable audio: {exc}") from exc
    try:
        if not container.streams.audio:
            raise UndecodableMedia("The recording has no audio")
        stream = container.streams.audio[0]
        seeked = start > 0 and preroll is not None
        if seeked:
            # From a little before it: a seek by bitrate lands near, not on, and the first frame
            # after a seek decodes as silence.
            container.seek(int(max(0.0, start - preroll) * av.time_base), backward=True, any_frame=False)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        parts: list[np.ndarray] = []
        origin: float | None = None
        held = 0

        def keep(frames) -> None:
            nonlocal origin, held
            for resampled in frames:
                if origin is None:
                    origin = float(resampled.time) if resampled.time is not None else 0.0
                samples = resampled.to_ndarray().reshape(-1)
                parts.append(samples)
                held += len(samples)

        try:
            for frame in container.decode(stream):
                keep(resampler.resample(frame))
                # Past the end by enough that the resampler has handed over all of it.
                if end is not None and origin is not None and origin + held / SAMPLE_RATE >= end + 0.1:
                    break
            else:
                keep(resampler.resample(None))
        except av.FFmpegError as exc:
            raise UndecodableMedia(f"Undecodable audio: {exc}") from exc
    finally:
        container.close()
    if origin is None:
        return np.zeros(0, dtype=np.float32)
    audio = np.concatenate(parts).astype(np.float32, copy=False) if parts else np.zeros(0, dtype=np.float32)
    if origin > start + 0.05:
        if seeked:
            return None
        # Decoded from the beginning, so nothing comes before ``origin``: the recording itself
        # starts there (an MP3's encoder delay, 0.05 s at 22.05 kHz). Silence stands in for the
        # gap, so the samples stay at their place on the recording's clock.
        gap = round((origin - start) * SAMPLE_RATE)
        audio = np.concatenate([np.zeros(gap, dtype=np.float32), audio])
        origin = start
    first = max(0, round((start - origin) * SAMPLE_RATE))
    last = len(audio) if end is None else max(first, round((end - origin) * SAMPLE_RATE))
    return audio[first:last]


def quietest_sample(audio: np.ndarray) -> int:
    """The sample at the middle of the quietest ``QUIET_SPAN_SECONDS`` of ``audio``; the later one
    of equals, so a stretch runs as close to its full length as it can."""
    frame = round(FRAME_SECONDS * SAMPLE_RATE)
    hop = round(HOP_SECONDS * SAMPLE_RATE)
    if len(audio) <= frame:
        return len(audio)
    squares = np.concatenate([[0.0], np.cumsum(audio.astype(np.float64) ** 2)])
    starts = np.arange(0, len(audio) - frame + 1, hop)
    energy = (squares[starts + frame] - squares[starts]) / frame
    span = max(1, round(QUIET_SPAN_SECONDS / HOP_SECONDS))
    if len(energy) > span:
        sums = np.concatenate([[0.0], np.cumsum(energy)])
        energy = (sums[span:] - sums[:-span]) / span
        offset = span // 2
    else:
        offset = 0
    best = len(energy) - 1 - int(np.argmin(energy[::-1]))
    return int(starts[min(best + offset, len(starts) - 1)] + frame // 2)


def boundary_cut(media: RemoteMedia, boundary: float, search_seconds: float) -> float | None:
    """Where a stretch ending near ``boundary`` ends and the next one starts: the quietest moment
    of the ``search_seconds`` before it. ``None`` when the recording ends before the boundary, so
    the stretch runs to the end and there is no next one.

    Both neighbours call it with the same arguments and decode the same seconds the same way, so
    they agree on the cut to the sample.
    """
    begin = max(0.0, boundary - search_seconds)
    window = decode_window(media, begin, boundary)
    wanted = round((boundary - begin) * SAMPLE_RATE)
    # A window short by more than a frame's worth: the recording ended inside it.
    if len(window) < wanted - round(0.05 * SAMPLE_RATE):
        return None
    return begin + quietest_sample(window) / SAMPLE_RATE
