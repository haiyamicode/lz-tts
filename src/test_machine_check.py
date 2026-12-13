"""The machine check a rented replica runs before its model download (src/machine_check.py)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import urllib.error
import urllib.request

from src import machine_check
from src.machine_check import DiskSpeed, Floors, Verdict


def test_disk_is_measured_uncached_and_the_test_file_removed(tmp_path):
    speed = machine_check.measure_disk(tmp_path, 32 * machine_check.MIB)
    assert speed.write_mbps > 0 and speed.read_mbps > 0 and speed.random_read_mbps > 0
    assert speed.method in ("direct", "fadvise")
    assert list(tmp_path.iterdir()) == []


def test_every_floor_not_met_is_a_reason_to_fail():
    disk = DiskSpeed(write_mbps=150, read_mbps=180, random_read_mbps=90, method="direct")
    verdict = machine_check.judge(Floors(disk_mbps=300, ram_gb=46, vram_gb=15.5), disk, 31.3, ("RTX 4090 Laptop", 16.0))
    assert verdict.status == "fail"
    assert verdict.reason == (
        "disk reads 180 MB/s < 300 MB/s; disk random 4 MiB reads 90 MB/s < 300 MB/s; RAM 31.3 GB < 46 GB"
    )
    assert verdict.to_json()["disk_read_mbps"] == 180


def test_a_machine_above_every_floor_passes_with_what_was_measured():
    disk = DiskSpeed(write_mbps=372, read_mbps=406, random_read_mbps=390, method="direct")
    verdict = machine_check.judge(Floors(disk_mbps=300, ram_gb=46, vram_gb=15.5), disk, 48.0, ("RTX 3090", 24.0))
    assert verdict.status == "pass"
    assert verdict.detail == (
        "disk read 406 MB/s, random 4 MiB 390 MB/s, write 372 MB/s (direct); RAM 48.0 GB; GPU RTX 3090 24.0 GB"
    )


def test_the_gpu_memory_free_is_told_not_judged():
    verdict = machine_check.judge(Floors(disk_mbps=0, vram_gb=15.5), None, 48.0, ("RTX 3090", 24.0, 2.1))
    assert verdict.status == "pass"
    assert verdict.detail == "RAM 48.0 GB; GPU RTX 3090 24.0 GB (2.1 GB free)"
    assert verdict.to_json()["vram_free_gb"] == 2.1


def test_an_unknown_gpu_fails_only_a_gpu_floor():
    assert machine_check.judge(Floors(disk_mbps=0), None, 48.0, None).status == "pass"
    failed = machine_check.judge(Floors(disk_mbps=0, vram_gb=15.5), None, 48.0, None)
    assert failed.reason == "GPU memory unknown < 15.5 GB"


def test_floors_come_from_the_env(monkeypatch):
    monkeypatch.setenv("LZAI_MACHINE_MIN_DISK_MBPS", "250")
    monkeypatch.setenv("LZAI_MACHINE_MIN_RAM_GB", "46")
    monkeypatch.delenv("LZAI_MACHINE_MIN_VRAM_GB", raising=False)
    assert Floors.from_env() == Floors(disk_mbps=250, ram_gb=46, vram_gb=0)


def test_ram_is_what_the_container_may_use():
    ram = machine_check.usable_ram_gb()
    assert ram is not None and ram > 0


def _get(port: int, path: str, host: str = "127.0.0.1") -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}{path}", timeout=5) as res:
            return res.status, json.loads(res.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_the_verdict_is_served_for_maydeploy_and_health_is_not_up():
    state = machine_check._State()
    server = machine_check.make_server(0, state)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _get(port, "/maydeploy/machine-check") == (200, {"status": "pending"})
        with state.lock:
            state.verdict = Verdict("fail", reason="disk reads 180 MB/s < 300 MB/s")
        assert _get(port, "/maydeploy/machine-check") == (
            200,
            {"status": "fail", "reason": "disk reads 180 MB/s < 300 MB/s"},
        )
        assert _get(port, "/health")[0] == 503
    finally:
        server.shutdown()


def test_wait_returns_the_verdict_or_fails_when_the_check_died(tmp_path, monkeypatch):
    result = tmp_path / "verdict.json"
    monkeypatch.setenv("LZAI_MACHINE_CHECK_RESULT", str(result))
    result.write_text(json.dumps({"status": "pass"}))
    assert machine_check.wait() == 0
    result.write_text(json.dumps({"status": "fail", "reason": "slow"}))
    assert machine_check.wait() == 1
    result.unlink()
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()
    assert machine_check.wait(gone.pid) == 1
    assert not os.path.exists(result)


def test_on_an_ipv6_host_it_answers_over_ipv6_and_ipv4():
    """SaladCloud's gateway reaches the container over IPv6 (the worker runs with HOST "::")."""
    server = machine_check.make_server(0, machine_check._State(), "::")
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port = server.server_address[1]
    try:
        assert _get(port, "/maydeploy/machine-check") == (200, {"status": "pending"})
        if _has_ipv6_loopback():
            assert _get(port, "/maydeploy/machine-check", "[::1]") == (200, {"status": "pending"})
    finally:
        server.shutdown()


def _has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
        return True
    except OSError:
        return False
