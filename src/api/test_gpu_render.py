"""The gpu-render engine: its requests, its child process, and where the worker offers it."""

import asyncio
import os
import stat
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.api import gpu_render, server
from src.api.gpu_render import GpuRender, GpuRenderConfig, GpuRenderRequest
from src.api.media import MediaCancelled, MediaInputError, MediaRuntimeError, MediaTimedOut

MAP = {"kind": "map", "stops": [{"lat": 21.0, "lng": 105.8, "label": "Hanoi"}], "seconds": 4}
SCENE = {"kind": "three", "script": "export default () => () => {}", "seconds": 2}


def _renderer(tmp_path: Path, body: str, **config) -> GpuRender:
    """An engine whose "node" is a shell script: ``$1`` is render.mjs, ``$2`` the job or --check."""
    node = tmp_path / "node"
    node.write_text(f"#!/bin/bash\n{body}\n")
    node.chmod(node.stat().st_mode | stat.S_IXUSR)
    engine = GpuRender(GpuRenderConfig(enabled=True, node=str(node), **config))
    engine.way, engine.problem = "nvidia", None
    return engine


def _render(engine: GpuRender, tmp_path: Path, request=SCENE, **kwargs):
    return engine.render(GpuRenderRequest.model_validate(request).request, {}, tmp_path, **kwargs)


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def test_requests_are_checked():
    assert GpuRenderRequest.model_validate(MAP).request.width == 1280
    assert GpuRenderRequest.model_validate(SCENE).request.kind == "three"
    assert GpuRenderRequest.model_validate({**SCENE, "transparent": True}).request.transparent
    file = {"name": "a.glb", "url": "https://cdn.example/a.glb"}
    bad = [
        {**MAP, "stops": []},
        {**MAP, "seconds": 61},
        {**MAP, "width": 1281},
        {**SCENE, "kind": "video"},
        {**SCENE, "stops": MAP["stops"]},
        {**MAP, "transparent": True},
        {**SCENE, "files": [file, file]},
        {**SCENE, "files": [{**file, "name": "../a.glb"}]},
    ]
    for request in bad:
        with pytest.raises(ValidationError):
            GpuRenderRequest.model_validate(request)


def test_check_reads_the_way_or_why_not(tmp_path):
    engine = _renderer(tmp_path, """echo '{"way":"nvidia","card":"RTX 3090","sandbox":"bwrap"}'""")
    engine.way, engine.problem = None, "not checked yet"
    asyncio.run(engine.check())
    assert (engine.way, engine.problem) == ("nvidia", None)

    engine = _renderer(tmp_path, """echo '{"way":null,"said":{"nvidia":"no WebGL"},"machine":"wsl"}'""")
    asyncio.run(engine.check())
    assert engine.way is None and "nvidia: no WebGL" in engine.problem

    engine = _renderer(tmp_path, "exit 3")
    asyncio.run(engine.check())
    assert "the check failed" in engine.problem

    engine.config.node = str(tmp_path / "missing")
    asyncio.run(engine.check())
    assert "the check failed" in engine.problem


def test_render_reports_and_answers(tmp_path):
    engine = _renderer(
        tmp_path,
        """[ -z "$SECRET_KEY" ] || exit 9
echo '{"stage":"rendering","done":1,"total":2}'
echo '{"stage":"rendering","done":2,"total":2}'
echo '{"path":"/x/video.mp4"}'""",
    )
    os.environ["SECRET_KEY"] = "never handed over"
    try:
        said = []
        path = asyncio.run(_render(engine, tmp_path, progress=lambda *step: said.append(step)))
    finally:
        del os.environ["SECRET_KEY"]
    assert path == Path("/x/video.mp4")
    assert said == [("rendering", 1, 2), ("rendering", 2, 2)]


def test_whose_fault_a_failure_is(tmp_path):
    with pytest.raises(MediaInputError, match="x is not defined"):
        asyncio.run(_render(_renderer(tmp_path, """echo '{"error":"x is not defined","input":true}'"""), tmp_path))
    with pytest.raises(MediaRuntimeError, match="tiles"):
        asyncio.run(_render(_renderer(tmp_path, """echo '{"error":"tiles","input":false}'"""), tmp_path))
    with pytest.raises(MediaRuntimeError, match="no answer"):
        asyncio.run(_render(_renderer(tmp_path, "exit 1"), tmp_path))


def test_cancel_and_timeout_leave_nothing_running(tmp_path):
    # Its child is in a session of its own, as Chrome in its sandbox is.
    body = f"setsid sleep 60 & echo $! > {tmp_path}/child; echo $$ > {tmp_path}/pid; wait"

    async def cancelled() -> None:
        engine = _renderer(tmp_path, body)
        event = asyncio.Event()
        asyncio.get_running_loop().call_later(0.5, event.set)
        with pytest.raises(MediaCancelled):
            await _render(engine, tmp_path, cancelled=event)

    async def timed_out() -> None:
        with pytest.raises(MediaTimedOut):
            await _render(_renderer(tmp_path, body, timeout_seconds=0.5), tmp_path, MAP)

    async def scene_timed_out() -> None:
        # The script's fault, so it is not tried again.
        with pytest.raises(MediaInputError, match="The scene took"):
            await _render(_renderer(tmp_path, body, timeout_seconds=0.5), tmp_path)

    for run in (cancelled, timed_out, scene_timed_out):
        asyncio.run(run())
        assert not _alive(int((tmp_path / "pid").read_text()))
        assert not _alive(int((tmp_path / "child").read_text()))


def test_too_much_graphics_memory_ends_the_render(tmp_path, monkeypatch):
    monkeypatch.setattr(gpu_render, "_WATCH_SECONDS", 0.05)
    monkeypatch.setattr(gpu_render, "graphics_memory_gb", lambda pid: 3.1)
    with pytest.raises(MediaInputError, match="graphics memory"):
        asyncio.run(_render(_renderer(tmp_path, "sleep 60"), tmp_path))


def test_worker_offers_it_only_where_it_draws(monkeypatch):
    from src import taskflow_worker as worker

    config = server.ServerConfig()
    assert "gpu-render" not in worker.served_task_types(config)
    config.gpu_render.enabled = True
    served = worker.served_task_types(config)
    assert "gpu-render" in served
    group = next(group for group in worker.task_groups(served, 8) if "gpu-render" in group.task_types)
    assert group.task_types == ("gpu-render",) and group.concurrency == 1

    monkeypatch.setattr(worker, "residency_snapshot", lambda: None)
    monkeypatch.setattr(worker, "deferred_engines", lambda: frozenset())
    from types import SimpleNamespace

    taskflow = SimpleNamespace(
        task_types=("gpu-render", "text-embed"), pull_task_types=(), swap_task_types=(), reported_state=None
    )
    monkeypatch.setattr(worker, "gpu_render_problem", lambda: "Chrome does not draw on the card")
    worker._update_pull_task_types(taskflow)
    assert taskflow.pull_task_types == ("text-embed",)
    assert taskflow.reported_state["unfit"] == {"gpu-render": "Chrome does not draw on the card"}
    monkeypatch.setattr(worker, "gpu_render_problem", lambda: None)
    worker._update_pull_task_types(taskflow)
    assert taskflow.pull_task_types == ("gpu-render", "text-embed")
