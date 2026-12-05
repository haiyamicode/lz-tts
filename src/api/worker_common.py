"""Small reusable process-worker transport for model-serving engines."""

from __future__ import annotations

import logging
import multiprocessing as mp
import os
import queue
import signal
import sys
import threading
import time
import uuid
from collections.abc import Callable
from multiprocessing.connection import wait as mp_connection_wait
from typing import Any

from fastapi import HTTPException

from ..heap_trim import IDLE_SECONDS, release_freed_heap
from ..process_guard import exit_with_parent, start_child
from .downloads import DownloadError

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(name)s: %(message)s",
    stream=sys.stdout,
)
_LOGGER = logging.getLogger(__name__)


def _process_exit_description(exitcode: int | None) -> str:
    if exitcode is None:
        return "exitcode unknown"
    if exitcode < 0:
        signum = -exitcode
        try:
            signame = signal.Signals(signum).name
        except ValueError:
            signame = f"signal {signum}"
        return f"exitcode {exitcode} ({signame})"
    return f"exitcode {exitcode}"


def error_response(exc: Exception) -> dict[str, Any]:
    """Serialize an exception across a multiprocessing queue."""
    if isinstance(exc, HTTPException):
        return {
            "ok": False,
            "status_code": exc.status_code,
            "detail": exc.detail,
        }
    if isinstance(exc, DownloadError):
        # 400 = the caller's URL, retrying cannot help; 503 = the origin failed twice, a later run may not
        # (as the in-process fetches answer).
        return {"ok": False, "status_code": exc.status_code, "detail": str(exc)}
    return {
        "ok": False,
        "status_code": 500,
        "error": type(exc).__name__,
        "detail": str(exc),
    }


class ChildWorkerDied(RuntimeError):
    """Raised when a child worker process exits without producing a response.

    Distinct from a normal ``HTTPException(502, ...)`` so the inference
    session can tell a per-lease failure (retry) apart from the underlying
    backend being dead (escalate to ``error`` and disable the engine).
    """

    def __init__(self, name: str, exit_detail: str):
        self.name = name
        self.exit_detail = exit_detail
        super().__init__(f"{name} worker exited without response ({exit_detail})")


def run_worker_loop(engine_name: str, handler: Callable[[str, Any], dict[str, Any]], request_queue: Any, response_queue: Any) -> None:
    """Run a simple action/payload worker loop."""
    exit_with_parent()
    _LOGGER.info("%s worker ready pid=%s", engine_name, os.getpid())
    # Model loading leaves freed checkpoint buffers behind: trim once idle.
    trim_pending = True
    while True:
        # After real work, return the freed heap once the queue stays empty.
        try:
            message = request_queue.get(timeout=IDLE_SECONDS) if trim_pending else request_queue.get()
        except queue.Empty:
            release_freed_heap()
            trim_pending = False
            continue
        if not isinstance(message, dict):
            response_queue.put({"ok": False, "status_code": 400, "detail": "invalid worker message", "request_id": None})
            continue

        request_id = message.get("request_id")
        action = message.get("action")
        payload = message.get("payload")
        if action == "shutdown":
            _LOGGER.info("%s worker shutting down pid=%s", engine_name, os.getpid())
            return

        trim_pending = trim_pending or str(action).rpartition(".")[2] != "health"
        try:
            response = handler(str(action), payload)
            if isinstance(response, dict):
                response_queue.put({**response, "request_id": request_id})
            else:
                response_queue.put({"ok": False, "status_code": 502, "detail": "invalid worker handler response", "request_id": request_id})
        except Exception as exc:  # pylint: disable=broad-exception-caught
            _LOGGER.exception("%s worker action failed: %s", engine_name, action)
            response_queue.put({**error_response(exc), "request_id": request_id})


class EngineClient:
    """One engine hosted in a shared worker process (``<engine>.<action>``)."""

    def __init__(self, worker: WorkerProcessClient, engine: str):
        self.worker = worker
        self.engine = engine

    def call(self, action: str, payload: Any | None = None) -> dict[str, Any]:
        return self.worker.call(f"{self.engine}.{action}", payload)


class WorkerProcessClient:
    """Parent-process helper for a single long-lived model worker."""

    def __init__(
        self,
        *,
        name: str,
        target: Callable[..., None],
        args: tuple[Any, ...] = (),
        stop_timeout: float = 10.0,
    ):
        self.name = name
        self.target = target
        self.args = args
        self.stop_timeout = stop_timeout
        self.process: mp.Process | None = None
        self.requests: Any | None = None
        self.responses: Any | None = None
        self.lock = threading.Lock()
        self.start_lock = threading.Lock()

    def start(self) -> None:
        with self.start_lock:
            if self.process is not None and self.process.is_alive():
                return
            ctx = mp.get_context("spawn")
            self.requests = ctx.Queue()
            self.responses = ctx.Queue()
            self.process = start_child(
                ctx,
                self.target,
                (*self.args, self.requests, self.responses),
                name=f"lzai-{self.name}-worker",
                daemon=False,
            )

    @staticmethod
    def _close_queues(*queues: Any) -> None:
        """Release queue pipes so reloading a worker does not leak fds/threads."""
        for worker_queue in queues:
            if worker_queue is None:
                continue
            try:
                worker_queue.cancel_join_thread()
                worker_queue.close()
            except Exception:  # pylint: disable=broad-exception-caught
                pass

    def stop(self) -> None:
        """Stop the child and guarantee it is gone before returning.

        The graceful shutdown message has to be sent *before* the queues are
        closed, otherwise the child keeps its model resident. SIGTERM is not
        enough for a child parked in an uninterruptible CUDA/driver call: it
        has to be escalated to SIGKILL, or the orphan keeps its multi-gigabyte
        CUDA context while the engine is respawned and OOMs on load.
        """
        with self.start_lock:
            process = self.process
            requests = self.requests
            if process is not None and process.is_alive() and requests is not None:
                try:
                    requests.put({"action": "shutdown", "payload": None})
                except Exception:  # pylint: disable=broad-exception-caught
                    _LOGGER.exception("Failed graceful %s worker shutdown", self.name)
                process.join(timeout=self.stop_timeout)
                if process.is_alive():
                    _LOGGER.warning(
                        "%s worker pid=%s ignored graceful shutdown; terminating",
                        self.name,
                        process.pid,
                    )
            if process is not None and process.is_alive():
                process.terminate()
                process.join(timeout=self.stop_timeout)
            if process is not None and process.is_alive():
                # SIGTERM is catchable and a CUDA-stuck child can defer it
                # forever. SIGKILL is not catchable: the kernel reaps the
                # process (and frees its CUDA context) as soon as it is
                # schedulable, so the next engine load is not racing a
                # still-resident orphan for VRAM.
                _LOGGER.error(
                    "%s worker pid=%s survived SIGTERM after %.0fs; sending SIGKILL",
                    self.name,
                    process.pid,
                    self.stop_timeout,
                )
                kill = getattr(process, "kill", None)
                if callable(kill):
                    kill()
                process.join(timeout=self.stop_timeout)
            if process is not None and process.is_alive():
                _LOGGER.error(
                    "%s worker pid=%s survived SIGKILL; its GPU memory may still be resident",
                    self.name,
                    process.pid,
                )
            self._close_queues(self.requests, self.responses)
            self.process = None
            self.requests = None
            self.responses = None

    def call(self, action: str, payload: Any | None = None) -> dict[str, Any]:
        self.start()
        if (
            self.process is None
            or self.requests is None
            or self.responses is None
            or not self.process.is_alive()
        ):
            raise HTTPException(status_code=503, detail=f"{self.name} worker is not running")

        request_id = uuid.uuid4().hex
        self.lock.acquire()
        if self.process is None or self.requests is None or self.responses is None:
            # The child died under the call this one queued behind, which dropped its queues.
            self.lock.release()
            raise HTTPException(status_code=503, detail=f"{self.name} worker is not running")
        started = time.perf_counter()
        _LOGGER.info(
            "%s worker request start action=%s request_id=%s pid=%s",
            self.name,
            action,
            request_id,
            self.process.pid if self.process is not None else None,
        )
        try:
            self.requests.put({"request_id": request_id, "action": action, "payload": payload})
            response_reader = getattr(self.responses, "_reader", None)
            if response_reader is None:
                raise HTTPException(status_code=502, detail=f"{self.name} worker response queue is not readable")
            while True:
                ready = mp_connection_wait([response_reader, self.process.sentinel])
                if response_reader not in ready:
                    self.process.join()
                    exit_detail = _process_exit_description(self.process.exitcode)
                    with self.start_lock:
                        if self.process is not None and self.process.exitcode is not None:
                            self._close_queues(self.requests, self.responses)
                            self.process = None
                            self.requests = None
                            self.responses = None
                    _LOGGER.error(
                        "%s worker exited without response action=%s request_id=%s %s elapsed=%.2fs",
                        self.name,
                        action,
                        request_id,
                        exit_detail,
                        time.perf_counter() - started,
                    )
                    raise ChildWorkerDied(self.name, exit_detail)
                response = self.responses.get()
                if not isinstance(response, dict):
                    raise HTTPException(status_code=502, detail=f"{self.name} worker returned invalid response")
                if response.get("request_id") == request_id:
                    break
                _LOGGER.warning(
                    "Discarding stale %s worker response action=%s expected_request_id=%s got_request_id=%s",
                    self.name,
                    action,
                    request_id,
                    response.get("request_id"),
                )
        finally:
            self.lock.release()

        elapsed = time.perf_counter() - started
        if response.get("ok"):
            _LOGGER.info(
                "%s worker request done action=%s request_id=%s elapsed=%.2fs",
                self.name,
                action,
                request_id,
                elapsed,
            )
            return response

        status_code = int(response.get("status_code") or 500)
        detail = response.get("detail") or response.get("error") or f"{self.name} worker failed"
        _LOGGER.warning(
            "%s worker request failed action=%s request_id=%s status_code=%s elapsed=%.2fs detail=%s",
            self.name,
            action,
            request_id,
            status_code,
            elapsed,
            detail,
        )
        raise HTTPException(status_code=status_code, detail=detail)
