"""``gpu-render``: 3D drawn on the graphics card in headless Chrome, as a silent MP4
(a WebM for a scene with a see-through background).

``map`` is a map animation (MapLibre over OpenFreeMap's tiles), ``three`` a three.js scene whose
script the caller wrote. The drawing is a Node program (``src/gpu_render``), started for one job and
gone with it, so between jobs the engine holds no memory; while one runs it counts as its footprint in
the on-demand budget (``load.footprints_gb.gpu_render``) and is stopped if it takes more.

The scene's script is not trusted: Chrome runs shut in (``src/gpu_render/chrome.sh``), with no
network, files, environment or other processes, and its requests are answered from a fixed list.

It runs on the home box only: the rented workers are containers in WSL2, which are given NVIDIA's CUDA
libraries and none of its graphics ones, so their image leaves ``src/gpu_render`` out. Drawing is tried
once at startup; until it has worked the worker does not take the task (``problem``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

import psutil
from pydantic import BaseModel, Field, field_validator, model_validator

from .job_progress import ProgressSink
from .media import MediaCancelled, MediaInputError, MediaRuntimeError, MediaTimedOut
from ..process_guard import exit_with_parent

_LOGGER = logging.getLogger(__name__)

RUNTIME_DIR = Path(__file__).resolve().parents[1] / "gpu_render"
MAX_SECONDS = 60
MAX_FILES = 20
#: One file of a scene, and all of them together.
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_FILES_BYTES = 200 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 120.0
_CHECK_TIMEOUT_SECONDS = 180.0
_WATCH_SECONDS = 0.5

_Side = Annotated[int, Field(ge=320, le=1920, multiple_of=2)]


class GpuRenderConfig(BaseModel):
    """The gpu-render engine (``src/gpu_render``; needs Node, its npm packages and its Chrome)."""

    enabled: bool = False
    node: str = "node"
    # The card, as in CUDA_VISIBLE_DEVICES (PCI-order index or UUID); unset = the first one there.
    gpu: str | None = None
    # Browsers one map is drawn in, side by side (~0.5 GB each). A scene always has one.
    map_pages: int = Field(default=2, ge=1, le=6)
    timeout_seconds: float = Field(default=1800.0, gt=0)
    # A render that takes more graphics memory than this is stopped: more would come out of the engines
    # loaded beside it. The same as its footprint (load.footprints_gb.gpu_render). Measured 2026-12-31 on
    # a 3090 with the rest of the card filled: an ordinary 1080p scene needs ~1 GB, one with eight 4K
    # textures and four 4096 shadow maps ~2.8 GB.
    memory_limit_gb: float = Field(default=3.0, gt=0)

    def time_limit(self, request: MapRenderRequest | ThreeRenderRequest) -> float:
        """A scene is a customer's own code: it gets three minutes and 20 s for each second of video
        (twice what the heaviest one measured took), so one that never ends does not hold the queue."""
        if isinstance(request, ThreeRenderRequest):
            return min(self.timeout_seconds, 180 + 20 * request.seconds)
        return self.timeout_seconds

    def card(self) -> str:
        return self.gpu or os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()


class MapStop(BaseModel):
    model_config = {"extra": "forbid"}

    lat: float = Field(ge=-85, le=85)
    lng: float = Field(ge=-180, le=180)
    label: str | None = Field(default=None, max_length=60)
    zoom: float | None = Field(default=None, ge=1, le=17)


class _Render(BaseModel):
    model_config = {"extra": "forbid"}

    seconds: float = Field(gt=0, le=MAX_SECONDS)
    width: _Side = 1280
    height: _Side = 720


class MapRenderRequest(_Render):
    kind: Literal["map"]
    stops: list[MapStop] = Field(min_length=1, max_length=10)
    style: Literal["dark", "light"] = "dark"
    color: str = Field(default="#d63010", pattern=r"^#[0-9a-fA-F]{6}$")
    route: bool = True


class SceneFile(BaseModel):
    model_config = {"extra": "forbid"}

    # The name the script knows it by; also how models name the textures beside them.
    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
    url: str = Field(min_length=1, max_length=2000)


class ThreeRenderRequest(_Render):
    kind: Literal["three"]
    script: str = Field(min_length=1, max_length=200_000)
    files: list[SceneFile] = Field(default_factory=list, max_length=MAX_FILES)
    # What the scene leaves empty is see-through, in a VP9 WebM instead of an MP4.
    transparent: bool = False

    @field_validator("files")
    @classmethod
    def _named_once(cls, files: list[SceneFile]) -> list[SceneFile]:
        if len({file.name for file in files}) != len(files):
            raise ValueError("two files have the same name")
        return files


class GpuRenderRequest(BaseModel):
    """The task's request: one of the two kinds, told apart by ``kind``."""

    request: Annotated[MapRenderRequest | ThreeRenderRequest, Field(discriminator="kind")]

    @model_validator(mode="before")
    @classmethod
    def _wrap(cls, value: Any) -> Any:
        return value if isinstance(value, dict) and set(value) == {"request"} else {"request": value}


class GpuRender:
    """Runs the drawing program: the startup check, and one job at a time."""

    def __init__(self, config: GpuRenderConfig) -> None:
        self.config = config
        self.way: str | None = None
        #: Why the worker does not take gpu-render work; None once Chrome is known to draw here.
        self.problem: str | None = "not checked yet"
        self._process: asyncio.subprocess.Process | None = None

    async def check(self) -> None:
        """Finds out whether, and which way, Chrome draws on the card."""
        started = time.monotonic()
        try:
            process = await self._spawn("--check", self.config.card())
            try:
                out, _ = await asyncio.wait_for(process.communicate(), _CHECK_TIMEOUT_SECONDS)
            finally:
                await _end(process)
            found = json.loads(out.decode().strip().splitlines()[-1])
        except (OSError, ValueError, IndexError, asyncio.TimeoutError) as exc:
            self.problem = f"the check failed: {exc!r}"
            _LOGGER.error("gpu-render is off on this machine: %s", self.problem)
            return
        self.way = found.get("way")
        if self.way is None:
            said = "; ".join(f"{way}: {text}" for way, text in (found.get("said") or {}).items())
            self.problem = f"Chrome does not draw on the card ({said})"[:500]
            _LOGGER.error("gpu-render is off on this machine: %s\n%s", said, found.get("machine"))
            return
        self.problem = None
        _LOGGER.info(
            "gpu-render ready way=%s card=%s elapsed=%.1fs",
            self.way,
            found.get("card"),
            time.monotonic() - started,
        )

    async def render(
        self,
        request: MapRenderRequest | ThreeRenderRequest,
        files: dict[str, Path],
        scratch: Path,
        progress: ProgressSink | None = None,
        cancelled: asyncio.Event | None = None,
    ) -> Path:
        """Draws ``request`` in ``scratch``; the video's path."""
        if self.problem is not None:
            raise MediaRuntimeError(f"gpu-render cannot run here: {self.problem}")
        body = request.model_dump(mode="json", exclude={"kind", "files"}, exclude_none=True)
        if isinstance(request, ThreeRenderRequest):
            body["files"] = {name: str(path) for name, path in files.items()}
        job = scratch / "job.json"
        job.write_text(
            json.dumps(
                {
                    "kind": request.kind,
                    "request": body,
                    "dir": str(scratch),
                    "way": self.way,
                    "gpu": self.config.card(),
                    "pages": self.config.map_pages,
                }
            )
        )
        limit = self.config.time_limit(request)
        process = await self._spawn(str(job))
        self._process = process
        reading = asyncio.ensure_future(self._read(process, progress))
        watching = [asyncio.ensure_future(self._watch_memory(process))]
        if cancelled is not None:
            watching.append(asyncio.ensure_future(_raise_once(cancelled)))
        try:
            await asyncio.wait(
                [reading, *watching],
                timeout=limit,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for watcher in watching:
                if watcher.done():
                    watcher.result()
            if not reading.done():
                if isinstance(request, ThreeRenderRequest):
                    # The script's own doing: tried again, it would only take as long again.
                    raise MediaInputError(f"The scene took more than {limit / 60:.0f} minutes to draw. Make it lighter.")
                raise MediaTimedOut(f"gpu-render took more than {limit:g} s")
            answer = reading.result()
        finally:
            for task in (reading, *watching):
                task.cancel()
            await _end(process)
            await asyncio.gather(reading, *watching, return_exceptions=True)
            self._process = None
        if "path" in answer:
            return Path(answer["path"])
        if answer.get("input"):
            raise MediaInputError(str(answer["error"]))
        raise MediaRuntimeError(f"gpu-render failed: {answer['error']}")

    async def stop(self) -> None:
        if self._process is not None:
            await _end(self._process)

    async def _spawn(self, *args: str) -> asyncio.subprocess.Process:
        # Only what Node and nvidia-smi need: none of the worker's keys.
        env = {name: os.environ[name] for name in ("PATH", "HOME", "LANG", "TMPDIR") if name in os.environ}
        return await asyncio.create_subprocess_exec(
            self.config.node,
            "render.mjs",
            *args,
            cwd=RUNTIME_DIR,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            start_new_session=True,
            preexec_fn=exit_with_parent if threading.current_thread() is threading.main_thread() else None,
        )

    async def _read(self, process: asyncio.subprocess.Process, progress: ProgressSink | None) -> dict[str, Any]:
        assert process.stdout is not None
        async for line in process.stdout:
            with contextlib.suppress(ValueError):
                said = json.loads(line)
                if "stage" not in said:
                    return said
                if progress is not None:
                    progress(said["stage"], said["done"], said["total"])
        return {"error": f"the renderer ended with code {await process.wait()} and no answer"}

    async def _watch_memory(self, process: asyncio.subprocess.Process) -> None:
        """Ends the render, as the caller's fault, once it takes more than ``memory_limit_gb``."""
        limit = self.config.memory_limit_gb
        while True:
            await asyncio.sleep(_WATCH_SECONDS)
            used = await asyncio.to_thread(graphics_memory_gb, process.pid)
            if used is not None and used > limit:
                raise MediaInputError(
                    f"The scene needs more than {limit:g} GB of graphics memory. "
                    "Use smaller textures and shadow maps, or fewer of them."
                )


async def _raise_once(cancelled: asyncio.Event) -> None:
    await cancelled.wait()
    raise MediaCancelled("gpu-render was cancelled")


def _family(pid: int) -> set[int]:
    try:
        return {pid, *(child.pid for child in psutil.Process(pid).children(recursive=True))}
    except psutil.Error:
        return set()


async def _end(process: asyncio.subprocess.Process) -> None:
    """The program and everything it started, gone. Chrome's sandbox has sessions of its own, so the
    group's signal does not reach it: its processes are ended by name."""
    family = await asyncio.to_thread(_family, process.pid) if process.returncode is None else set()
    for pid in family:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(process.pid, signal.SIGKILL)
    await process.wait()


def _graphics_processes() -> Iterator[tuple[int, int | None]]:
    import pynvml

    pynvml.nvmlInit()
    try:
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            for found in pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle):
                yield found.pid, found.usedGpuMemory
    finally:
        pynvml.nvmlShutdown()


def graphics_memory_gb(pid: int) -> float | None:
    """The graphics memory ``pid`` and its children hold; None where the driver does not say."""
    try:
        family = _family(pid)
        held = [used for owner, used in _graphics_processes() if owner in family]
    except Exception:  # noqa: BLE001 (no NVML here: nothing to measure with)
        return None
    if any(used is None for used in held):
        return None
    return sum(used or 0 for used in held) / 1024**3
