"""A rented machine an H3 job showed too slow stops taking H3 work and fails its machine check (src/machine_fitness.py)."""

from __future__ import annotations

import asyncio
import json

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
        async def request(self, op, body, timeout, cancelled=None, stall_seconds=None):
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
