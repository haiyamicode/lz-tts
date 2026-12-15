"""eSpeak NG in a child process.

The C library can crash outright on some text (12-15: a Portuguese line with
``*¾`` and ``©`` segfaulted it). In the worker that killed the whole process,
and the run, handed out again, killed the next one. Here each process sends
its eSpeak calls to one child of its own: a crash ends only the child, the call
raises ``EspeakCrashed`` for that one text, and the next call starts a new
child.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import sys
import threading
import time
import unicodedata
from multiprocessing.connection import Connection
from typing import Any

_LOGGER = logging.getLogger(__name__)

# Far longer than any text takes; a hung child is killed and replaced.
_CALL_TIMEOUT_S = 60.0

# The child is a bare interpreter running only this: it imports nothing of
# ours, so it starts the same from any entry point and holds little memory.
SERVE_CODE = """
import sys
import time
from multiprocessing.connection import Connection
from piper_phonemize import phonemize_espeak, phonemize_espeak_with_mapping

functions = {
    "phonemize": phonemize_espeak,
    "phonemize_with_mapping": phonemize_espeak_with_mapping,
}
conn = Connection(int(sys.argv[1]))
while True:
    # Calls come in bursts (several per sentence). Waiting on a hot core for a
    # moment keeps it at full clock; blocking straight away let it drop to idle
    # speed between calls and made every call ~2x slower (schedutil, 12-15).
    deadline = time.monotonic() + 0.02
    while not conn.poll(0) and time.monotonic() < deadline:
        pass
    try:
        name, args = conn.recv()
    except (EOFError, OSError):
        break
    try:
        conn.send((True, functions[name](*args)))
    except Exception as error:
        conn.send((False, (type(error).__name__, str(error))))
"""


class EspeakCrashed(RuntimeError):
    """eSpeak died (or hung) on this text; the worker carries on."""


def _wait_for_reply(conn: Connection) -> bool:
    # A call takes a few ms: spin through it so this core stays at full clock
    # too (see the child's wait), then block.
    deadline = time.monotonic() + 0.02
    while time.monotonic() < deadline:
        if conn.poll(0):
            return True
    return conn.poll(_CALL_TIMEOUT_S)


class EspeakProcess:
    def __init__(self, code: str = SERVE_CODE) -> None:
        self._code = code
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._conn: Connection | None = None

    def call(self, name: str, *args: Any) -> Any:
        # eSpeak is not thread-safe either: one call at a time per child.
        with self._lock:
            conn = self._ensure_started()
            try:
                conn.send((name, args))
                if not _wait_for_reply(conn):
                    self._stop()
                    raise EspeakCrashed(f"eSpeak hung for {_CALL_TIMEOUT_S:.0f} s on this text")
                ok, value = conn.recv()
            except (EOFError, OSError):
                exitcode = self._stop()
                _LOGGER.error("eSpeak child crashed (exit code %s); starting a new one", exitcode)
                raise EspeakCrashed(f"eSpeak crashed on this text (exit code {exitcode})") from None
        if ok:
            return value
        error_type, message = value
        if error_type == "ValueError":
            raise ValueError(message)
        raise RuntimeError(message)

    def _ensure_started(self) -> Connection:
        if self._process is not None and self._process.poll() is None and self._conn is not None:
            return self._conn
        self._stop()
        parent, child = socket.socketpair()
        try:
            process = subprocess.Popen(
                [sys.executable, "-c", self._code, str(child.fileno())],
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)},
            )
        finally:
            child.close()
        self._process, self._conn = process, Connection(parent.detach())
        return self._conn

    def _stop(self) -> int | None:
        process, conn = self._process, self._conn
        self._process = self._conn = None
        if conn is not None:
            conn.close()
        if process is None:
            return None
        if process.poll() is None:
            process.kill()
        try:
            return process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None


_PROCESS = EspeakProcess()

# Symbols, emoji and private-use/unassigned code points: our voices don't read
# them, and they are what tripped eSpeak (``¾``, ``©``). One space each keeps
# every other character at its index, so word offsets from eSpeak still match.
_DROPPED_CATEGORIES = frozenset({"So", "Co", "Cn"})
_KEPT = frozenset("°")  # "25°" is read as degrees


def speakable_text(text: str) -> str:
    return "".join(
        " " if unicodedata.category(char) in _DROPPED_CATEGORIES and char not in _KEPT else char
        for char in text
    )


def phonemize_espeak(text: str, voice: str, data_path=None) -> list:
    return _PROCESS.call("phonemize", speakable_text(text), voice, data_path)


def phonemize_espeak_with_mapping(text: str, voice: str, data_path=None):
    return _PROCESS.call("phonemize_with_mapping", speakable_text(text), voice, data_path)
