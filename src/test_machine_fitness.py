"""A rented machine an H3 job showed too slow stops taking H3 work and fails its machine check (src/machine_fitness.py)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from src import machine_fitness, taskflow_worker
from src.machine_fitness import H3_TASK_TYPES


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    monkeypatch.setenv("LZAI_MACHINE_CHECK_RESULT", str(tmp_path / "machine-check.json"))
    machine_fitness._reset()
    yield
    machine_fitness._reset()


def test_our_own_boxes_are_never_marked(monkeypatch):
    monkeypatch.delenv("LZAI_MACHINE_CHECK", raising=False)
    assert machine_fitness.mark_unfit(H3_TASK_TYPES, "imagegen: made no progress for 600 s") is False
    assert machine_fitness.unfit_task_types() == {}
    assert machine_fitness.verdict() is None


def test_a_rented_machine_serves_its_startup_verdict_until_a_job_fails_it(monkeypatch, tmp_path):
    monkeypatch.setenv("LZAI_MACHINE_CHECK", "1")
    assert machine_fitness.verdict() is None  # no verdict written yet
    passed = {"status": "pass", "detail": "disk read 2676 MB/s; RAM 62.8 GB; GPU NVIDIA GeForce RTX 3090 24.0 GB"}
    (tmp_path / "machine-check.json").write_text(json.dumps(passed))
    assert machine_fitness.verdict() == passed

    reason = "imagegen: media runtime imagegen made no progress for 600 s"
    assert machine_fitness.mark_unfit(H3_TASK_TYPES, reason) is True
    assert machine_fitness.mark_unfit(H3_TASK_TYPES, "imagegen: again") is False  # already known
    assert machine_fitness.unfit_task_types() == {task_type: reason for task_type in H3_TASK_TYPES}
    assert machine_fitness.verdict() == {"status": "fail", "reason": reason}


def _worker(task_types: tuple[str, ...]) -> taskflow_worker.TaskflowWorker:
    return taskflow_worker.TaskflowWorker(base_url="http://taskflow", worker_token="t", worker_id="w", task_types=task_types)


def test_the_worker_stops_pulling_what_the_machine_cannot_run(monkeypatch):
    monkeypatch.setattr(taskflow_worker, "deferred_engines", lambda: frozenset())
    monkeypatch.setattr(taskflow_worker, "residency_snapshot", lambda: None)
    worker = _worker(("tts-synthesis", "generate-music", "imagegen", "lipsync", "videogen", "videogen-chain-decode"))

    taskflow_worker._update_pull_task_types(worker)
    assert worker.pull_task_types == worker.task_types

    monkeypatch.setenv("LZAI_MACHINE_CHECK", "1")
    machine_fitness.mark_unfit(H3_TASK_TYPES, "imagegen: media runtime imagegen made no progress for 600 s")
    taskflow_worker._update_pull_task_types(worker)
    assert worker.pull_task_types == ("tts-synthesis", "generate-music")
    assert worker.reported_state["pulling"] == ["tts-synthesis", "generate-music"]
    assert sorted(worker.reported_state["unfit"]) == sorted(H3_TASK_TYPES)


def test_an_h3_job_that_stalls_marks_a_rented_machine_and_its_check_fails(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from src.api import server
    from src.api.media import MediaStalled

    monkeypatch.setenv("LZAI_MACHINE_CHECK", "1")
    (tmp_path / "machine-check.json").write_text(json.dumps({"status": "pass", "detail": "fast disk"}))
    config = server.ServerConfig()
    config.media.imagegen = True

    class StuckRuntime:
        async def request(self, op, body, timeout, cancelled=None, stall_seconds=None, pace=None):
            raise MediaStalled(f"media runtime {op} made no progress for {stall_seconds:.0f} s")

    async def ready(engine, *, timeout=None):
        return None

    class Session:
        def __init__(self):
            self.config = config

    monkeypatch.setattr(server, "_server_config", server._server_config)  # create_app sets it
    monkeypatch.setattr(server, "_await_engine_ready", ready)
    monkeypatch.setattr(server, "_ensure_media_runtime", lambda: StuckRuntime())
    monkeypatch.setattr(server, "_media_scratch_dir", lambda prefix: tmp_path / prefix)
    client = TestClient(server.create_app(session=Session()))  # no lifespan: nothing starts
    assert client.get("/maydeploy/machine-check").json() == {"status": "pass", "detail": "fast disk"}

    with pytest.raises(MediaStalled):
        asyncio.run(server.LzTtsInferenceSession._render_h3(None, "imagegen", {"prompt": "a still"}))

    assert set(machine_fitness.unfit_task_types()) == H3_TASK_TYPES
    answer = client.get("/maydeploy/machine-check")  # unauthenticated, like /health
    assert answer.status_code == 200
    assert answer.json() == {"status": "fail", "reason": "imagegen: media runtime imagegen made no progress for 600 s"}


def test_our_own_boxes_answer_no_machine_check(monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import server

    monkeypatch.delenv("LZAI_MACHINE_CHECK", raising=False)
    monkeypatch.setattr(server, "_server_config", server._server_config)  # create_app sets it

    class Session:
        config = server.ServerConfig()

    assert TestClient(server.create_app(session=Session())).get("/maydeploy/machine-check").status_code == 404


def _render_h3_with(monkeypatch, tmp_path, runtime) -> "Any":
    from src.api import server

    config = server.ServerConfig()
    config.media.imagegen = True

    async def ready(engine, *, timeout=None):
        return None

    monkeypatch.setattr(server, "_server_config", config)
    monkeypatch.setattr(server, "_await_engine_ready", ready)
    monkeypatch.setattr(server, "_ensure_media_runtime", lambda: runtime)
    monkeypatch.setattr(server, "_media_scratch_dir", lambda prefix: tmp_path / prefix)
    return lambda: asyncio.run(server.LzTtsInferenceSession._render_h3(None, "imagegen", {"prompt": "a still"}))


def test_only_a_rented_machine_is_held_to_the_h3_pace(monkeypatch, tmp_path):
    from src.api.media import H3Pace, MediaTooSlow

    asked: list = []

    class SlowRuntime:
        async def request(self, op, body, timeout, cancelled=None, stall_seconds=None, pace=None):
            asked.append(pace)
            raise MediaTooSlow(f"media runtime {op} too slow: step 2/50 took over 30 s")

    render = _render_h3_with(monkeypatch, tmp_path, SlowRuntime())

    monkeypatch.delenv("LZAI_MACHINE_CHECK", raising=False)
    with pytest.raises(MediaTooSlow):
        render()
    assert asked == [None]
    assert machine_fitness.unfit_task_types() == {}

    monkeypatch.setenv("LZAI_MACHINE_CHECK", "1")
    with pytest.raises(MediaTooSlow):
        render()
    assert asked[1] == H3Pace(first_step_seconds=300.0, step_seconds=30.0)
    assert machine_fitness.unfit_task_types() == {
        task_type: "imagegen: media runtime imagegen too slow: step 2/50 took over 30 s" for task_type in H3_TASK_TYPES
    }


class _Inference:
    """The worker's inference session, as the test still sees it."""

    def __init__(self, render, enabled: bool = True):
        from src.api import server

        self.config = server.ServerConfig()
        self.config.media.h3_fitness_test = enabled
        self._render = render
        self.asked: list = []

    async def execute(self, operation, request_data, progress=None, cancelled=None):
        self.asked.append((operation, request_data))
        return await self._render()


H3_AND_MORE = ("tts-synthesis", "generate-music", "imagegen", "lipsync", "videogen", "videogen-chain-decode")


async def _pull_until_tested(worker, inference) -> list[tuple[str, ...]]:
    pulled = []
    for _ in range(50):
        taskflow_worker._update_pull_task_types(worker, inference)
        pulled.append(worker.pull_task_types)
        if machine_fitness._h3_test == "done":
            taskflow_worker._update_pull_task_types(worker, inference)
            pulled.append(worker.pull_task_types)
            return pulled
        await asyncio.sleep(0.01)
    raise AssertionError("the test still never finished")


def test_a_rented_worker_takes_h3_work_once_its_test_still_renders(monkeypatch):
    monkeypatch.setattr(taskflow_worker, "deferred_engines", lambda: frozenset())
    monkeypatch.setattr(taskflow_worker, "residency_snapshot", lambda: None)
    monkeypatch.setenv("LZAI_MACHINE_CHECK", "1")
    released = []

    class Rendered:
        def release(self):
            released.append(True)

    async def render():
        await asyncio.sleep(0.05)
        return Rendered()

    inference = _Inference(render)
    worker = _worker(H3_AND_MORE)
    pulled = asyncio.run(_pull_until_tested(worker, inference))

    assert pulled[0] == ("tts-synthesis", "generate-music")  # H3 waits for the still
    assert pulled[-1] == H3_AND_MORE
    assert inference.asked == [("imagegen", machine_fitness.H3_TEST_STILL)]  # once
    assert released == [True]
    assert machine_fitness.verdict() is None  # no startup verdict in this test, and no fail


def test_a_test_still_too_slow_keeps_h3_off_the_machine(monkeypatch, tmp_path):
    from src.api.media import MediaTooSlow

    monkeypatch.setattr(taskflow_worker, "deferred_engines", lambda: frozenset())
    monkeypatch.setattr(taskflow_worker, "residency_snapshot", lambda: None)
    monkeypatch.setenv("LZAI_MACHINE_CHECK", "1")

    async def render():
        # What _render_h3 does with a job too slow on a rented machine.
        machine_fitness.mark_unfit(H3_TASK_TYPES, "imagegen: media runtime imagegen too slow: step 2/50 took over 30 s")
        raise MediaTooSlow("media runtime imagegen too slow: step 2/50 took over 30 s")

    worker = _worker(H3_AND_MORE)
    pulled = asyncio.run(_pull_until_tested(worker, _Inference(render)))

    assert pulled[-1] == ("tts-synthesis", "generate-music")
    assert machine_fitness.verdict()["status"] == "fail"


def test_a_test_still_that_fails_for_another_reason_does_not_keep_h3_off(monkeypatch):
    """A bug of ours must not ban every machine: the machine takes H3 work as it would have."""
    monkeypatch.setattr(taskflow_worker, "deferred_engines", lambda: frozenset())
    monkeypatch.setattr(taskflow_worker, "residency_snapshot", lambda: None)
    monkeypatch.setenv("LZAI_MACHINE_CHECK", "1")

    async def render():
        raise RuntimeError("imagegen backend failed to load")

    worker = _worker(H3_AND_MORE)
    pulled = asyncio.run(_pull_until_tested(worker, _Inference(render)))

    assert pulled[-1] == H3_AND_MORE
    assert machine_fitness.unfit_task_types() == {}


def test_no_test_still_on_our_own_boxes_or_when_it_is_off(monkeypatch):
    monkeypatch.setattr(taskflow_worker, "deferred_engines", lambda: frozenset())
    monkeypatch.setattr(taskflow_worker, "residency_snapshot", lambda: None)

    async def render():
        raise AssertionError("no test still here")

    worker = _worker(H3_AND_MORE)
    monkeypatch.delenv("LZAI_MACHINE_CHECK", raising=False)
    taskflow_worker._update_pull_task_types(worker, _Inference(render))
    assert worker.pull_task_types == H3_AND_MORE

    monkeypatch.setenv("LZAI_MACHINE_CHECK", "1")
    taskflow_worker._update_pull_task_types(worker, _Inference(render, enabled=False))
    assert worker.pull_task_types == H3_AND_MORE
    assert machine_fitness._h3_test is None
