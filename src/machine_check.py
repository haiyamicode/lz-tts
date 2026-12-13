"""Checks the machine a rented container landed on, before it downloads ~90 GB of models onto it.

A rented replica can land on a machine that cannot run the media models: on 2026-12-12 a SaladCloud
node paged the 40 GB of H3 weights from its disk on every step (an imagegen at 407 s a step, a
lipsync that never started). Nothing measured the machine, so it took jobs for hours. This runs
first in docker/entrypoint.sh when ``LZAI_MACHINE_CHECK=1``: it measures the disk the models live
on, the RAM the container may use and the GPU, and serves its verdict to maydeploy at
``/maydeploy/machine-check`` on ``$PORT`` (maydeploy's machine check protocol: ``pending``, then
``pass`` or ``fail``). maydeploy bans a machine that fails and moves the replica to another one.

Floors (env; 0 turns one off):
- ``LZAI_MACHINE_MIN_DISK_MBPS`` (default 300): uncached reads, sequential and random 4 MiB, MB/s.
  The home box reads its models from a SATA SSD at ~530 MB/s and renders fine; a hard disk or a
  throttled virtual disk reads well under 300.
- ``LZAI_MACHINE_MIN_RAM_GB`` (default 0): the RAM the container may use (its cgroup limit, else
  the host's), GiB.
- ``LZAI_MACHINE_MIN_VRAM_GB`` (default 0): the first GPU's memory, GiB.

Only the standard library: it runs before ``uv sync``, on the image's system Python.

    python -m src.machine_check serve   # measure, serve the verdict until stopped
    python -m src.machine_check wait [serve pid]   # block until the verdict; exit 0 pass, 1 fail
"""

from __future__ import annotations

import json
import mmap
import os
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

CHECK_PATH = "/maydeploy/machine-check"
MIB = 1024**2
GIB = 1024**3
#: Bytes per write and per sequential read; O_DIRECT needs aligned sizes and buffers.
BLOCK = 8 * MIB
#: The random reads: the size of the pages dynamic loading pulls in, and how many of them.
RANDOM_BLOCK = 4 * MIB
RANDOM_READS = 256
#: One phase (write, sequential read, random read) stops after this long and is judged on what it did.
PHASE_SECONDS = 120.0


@dataclass
class Floors:
    disk_mbps: float = 300.0
    ram_gb: float = 0.0
    vram_gb: float = 0.0

    @classmethod
    def from_env(cls) -> "Floors":
        def number(name: str, default: float) -> float:
            value = os.environ.get(name, "").strip()
            return float(value) if value else default

        return cls(
            disk_mbps=number("LZAI_MACHINE_MIN_DISK_MBPS", 300.0),
            ram_gb=number("LZAI_MACHINE_MIN_RAM_GB", 0.0),
            vram_gb=number("LZAI_MACHINE_MIN_VRAM_GB", 0.0),
        )


@dataclass
class DiskSpeed:
    write_mbps: float
    read_mbps: float
    random_read_mbps: float
    #: "direct" (O_DIRECT, the page cache bypassed) or "fadvise" (cache dropped before each read).
    method: str


@dataclass
class Verdict:
    status: str  # "pending" | "pass" | "fail"
    reason: str | None = None
    detail: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        body: dict[str, Any] = {"status": self.status, **self.metrics}
        if self.reason is not None:
            body["reason"] = self.reason
        if self.detail is not None:
            body["detail"] = self.detail
        return body


def _aligned_buffer(size: int) -> mmap.mmap:
    """Page-aligned memory, as O_DIRECT reads and writes need."""
    return mmap.mmap(-1, size)


def _open_direct(path: Path, flags: int) -> tuple[int, bool]:
    """Opens ``path`` with O_DIRECT where the filesystem takes it; the bool says whether it did."""
    direct = getattr(os, "O_DIRECT", 0)
    if direct:
        try:
            return os.open(path, flags | direct, 0o600), True
        except OSError:
            pass
    return os.open(path, flags, 0o600), False


def _drop_cache(fd: int) -> None:
    os.fsync(fd)
    if hasattr(os, "posix_fadvise"):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def _mbps(done: int, seconds: float) -> float:
    return round(done / MIB / max(seconds, 1e-6), 1)


def measure_disk(directory: Path, size_bytes: int, phase_seconds: float = PHASE_SECONDS) -> DiskSpeed:
    """Writes ``size_bytes`` of random data under ``directory`` and reads it back uncached.

    O_DIRECT bypasses the page cache, so a read comes off the disk however much RAM is free. A
    filesystem without it (some overlays) is measured with its cache dropped before each read.
    Each phase stops after ``phase_seconds`` and is judged on the bytes it moved by then.
    """
    directory.mkdir(parents=True, exist_ok=True)
    size_bytes = max(BLOCK, size_bytes - size_bytes % BLOCK)
    path = directory / ".machine-check.bin"
    buffer = _aligned_buffer(BLOCK)
    buffer.write(os.urandom(BLOCK))
    try:
        fd, direct = _open_direct(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        written = 0
        start = time.monotonic()
        try:
            while written < size_bytes and time.monotonic() - start < phase_seconds:
                try:
                    written += os.pwritev(fd, [buffer], written)
                except OSError:
                    if not direct or written:
                        raise
                    # The open took O_DIRECT but the write does not (EINVAL): measure it buffered.
                    os.close(fd)
                    fd, direct = os.open(path, os.O_WRONLY | os.O_TRUNC, 0o600), False
            os.fsync(fd)
            write_seconds = time.monotonic() - start
            if not direct:
                _drop_cache(fd)
        finally:
            os.close(fd)

        def read(offsets: list[int], block: int) -> float:
            fd, read_direct = _open_direct(path, os.O_RDONLY)
            view = _aligned_buffer(block)
            done = 0
            try:
                if not read_direct:
                    _drop_cache(fd)
                begin = time.monotonic()
                for offset in offsets:
                    if time.monotonic() - begin >= phase_seconds:
                        break
                    done += os.preadv(fd, [view], offset)
                return _mbps(done, time.monotonic() - begin)
            finally:
                os.close(fd)
                view.close()

        sequential = read(list(range(0, written, BLOCK)), BLOCK)
        slots = max(1, written // RANDOM_BLOCK)
        rng = random.Random(written)
        random_offsets = [rng.randrange(slots) * RANDOM_BLOCK for _ in range(RANDOM_READS)]
        random_read = read(random_offsets, RANDOM_BLOCK)
        return DiskSpeed(
            write_mbps=_mbps(written, write_seconds),
            read_mbps=sequential,
            random_read_mbps=random_read,
            method="direct" if direct else "fadvise",
        )
    finally:
        buffer.close()
        path.unlink(missing_ok=True)


def usable_ram_gb() -> float | None:
    """The RAM this container may use: its cgroup limit (v2, else v1), capped at the host's, GiB."""
    host = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                host = int(line.split()[1]) * 1024
                break
    except OSError:
        pass
    limit = None
    for candidate in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            text = Path(candidate).read_text().strip()
        except OSError:
            continue
        if text.isdigit() and int(text) < 1 << 60:
            limit = int(text)
        break
    values = [v for v in (limit, host) if v]
    return round(min(values) / GIB, 1) if values else None


def gpu() -> tuple[str, float] | tuple[str, float, float] | None:
    """The first GPU's name, memory and memory free (GiB), from nvidia-smi; None without one.

    The free memory is only told (detail, metrics), never judged: on a rented Windows box (SaladCloud
    runs us in WSL2) the desktop holds part of the card, and an H3 job that runs out of it crawls."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    first = out.strip().splitlines()[0] if out.strip() else ""
    rest, _, free_mib = first.rpartition(",")
    name, _, mib = rest.rpartition(",")
    try:
        total_gb = round(float(mib) / 1024, 1)
    except ValueError:
        return None
    try:
        return name.strip(), total_gb, round(float(free_mib) / 1024, 1)
    except ValueError:
        return name.strip(), total_gb


def judge(
    floors: Floors,
    disk: DiskSpeed | None,
    ram_gb: float | None,
    card: tuple[str, float] | tuple[str, float, float] | None,
) -> Verdict:
    """The verdict on what was measured: every floor not met is a reason to fail."""
    failures: list[str] = []
    parts: list[str] = []
    metrics: dict[str, Any] = {}
    if disk is not None:
        metrics.update(
            disk_write_mbps=disk.write_mbps,
            disk_read_mbps=disk.read_mbps,
            disk_random_read_mbps=disk.random_read_mbps,
            disk_method=disk.method,
        )
        parts.append(
            f"disk read {disk.read_mbps:.0f} MB/s, random 4 MiB {disk.random_read_mbps:.0f} MB/s, "
            f"write {disk.write_mbps:.0f} MB/s ({disk.method})"
        )
        if floors.disk_mbps > 0:
            if disk.read_mbps < floors.disk_mbps:
                failures.append(f"disk reads {disk.read_mbps:.0f} MB/s < {floors.disk_mbps:.0f} MB/s")
            if disk.random_read_mbps < floors.disk_mbps:
                failures.append(
                    f"disk random 4 MiB reads {disk.random_read_mbps:.0f} MB/s < {floors.disk_mbps:.0f} MB/s"
                )
    if ram_gb is not None:
        metrics["ram_gb"] = ram_gb
        parts.append(f"RAM {ram_gb:.1f} GB")
    if floors.ram_gb > 0 and (ram_gb is None or ram_gb < floors.ram_gb):
        failures.append(f"RAM {'unknown' if ram_gb is None else f'{ram_gb:.1f} GB'} < {floors.ram_gb:g} GB")
    if card is not None:
        metrics.update(gpu=card[0], vram_gb=card[1])
        part = f"GPU {card[0]} {card[1]:.1f} GB"
        if len(card) > 2:
            metrics["vram_free_gb"] = card[2]
            part += f" ({card[2]:.1f} GB free)"
        parts.append(part)
    if floors.vram_gb > 0 and (card is None or card[1] < floors.vram_gb):
        failures.append(
            f"GPU memory {'unknown' if card is None else f'{card[1]:.1f} GB'} < {floors.vram_gb:g} GB"
        )
    detail = "; ".join(parts) or None
    if failures:
        return Verdict("fail", reason="; ".join(failures), detail=detail, metrics=metrics)
    return Verdict("pass", detail=detail, metrics=metrics)


def run_check(directory: Path, size_bytes: int, floors: Floors) -> Verdict:
    try:
        disk = measure_disk(directory, size_bytes) if floors.disk_mbps > 0 else None
    except OSError as exc:
        return Verdict("fail", reason=f"disk check failed: {exc}")
    return judge(floors, disk, usable_ram_gb(), gpu())


def result_path() -> Path:
    return Path(os.environ.get("LZAI_MACHINE_CHECK_RESULT", "/tmp/lzai-machine-check.json"))


class _State:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.verdict = Verdict("pending")


def make_server(port: int, state: _State, host: str = "") -> ThreadingHTTPServer:
    """The verdict's server on ``host`` (the worker's own ``HOST``): an IPv6 address such as ``::``
    listens on IPv6 and, where the kernel allows, IPv4 too (SaladCloud's gateway comes over IPv6)."""

    class Server(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

        def server_bind(self) -> None:
            if self.address_family == socket.AF_INET6:
                try:
                    self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
                except OSError:
                    pass
            super().server_bind()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (http.server's name)
            path = self.path.split("?", 1)[0]
            if path == CHECK_PATH:
                with state.lock:
                    self._json(200, state.verdict.to_json())
            elif path == "/health":
                # Not joined yet: the worker serves its own /health once it starts.
                self._json(503, {"status": "starting", "reason": "machine check"})
            else:
                self._json(404, {"error": "not found"})

        def _json(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (http.server's name)
            pass

    return Server((host, port), Handler)


def serve() -> None:
    """Serves the verdict on $PORT and measures; keeps serving until stopped (the entrypoint stops it)."""
    result_path().unlink(missing_ok=True)
    state = _State()
    server = make_server(int(os.environ.get("PORT", "8000")), state, os.environ.get("HOST", ""))
    threading.Thread(target=server.serve_forever, name="machine-check-http", daemon=True).start()
    directory = Path(os.environ.get("LZAI_MACHINE_CHECK_DIR", "/app/data"))
    size = int(float(os.environ.get("LZAI_MACHINE_CHECK_DISK_GB", "4")) * GIB)
    floors = Floors.from_env()
    print(
        f"[machine-check] measuring {directory} ({size / GIB:g} GiB), floors: disk {floors.disk_mbps:g} MB/s, "
        f"RAM {floors.ram_gb:g} GB, GPU {floors.vram_gb:g} GB",
        flush=True,
    )
    verdict = run_check(directory, size, floors)
    with state.lock:
        state.verdict = verdict
    result_path().write_text(json.dumps(verdict.to_json()))
    print(f"[machine-check] {verdict.status}: {verdict.reason or verdict.detail}", flush=True)
    threading.Event().wait()


def wait(server_pid: int | None = None) -> int:
    """Blocks until ``serve`` has written the verdict; 0 for pass, 1 for fail (or ``serve`` gone without one)."""
    path = result_path()
    while True:
        try:
            status = json.loads(path.read_text()).get("status")
        except (OSError, ValueError):
            status = None
        if status in ("pass", "fail"):
            return 0 if status == "pass" else 1
        if server_pid is not None and not _alive(server_pid):
            print("[machine-check] the check exited without a verdict", file=sys.stderr, flush=True)
            return 1
        time.sleep(1)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A child that exited but was not reaped yet still answers; its state says it is gone.
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def main(argv: list[str]) -> int:
    command = argv[1] if len(argv) > 1 else ""
    if command == "serve":
        serve()
        return 0
    if command == "wait":
        return wait(int(argv[2]) if len(argv) > 2 else None)
    print("usage: python -m src.machine_check serve | wait [serve pid]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
