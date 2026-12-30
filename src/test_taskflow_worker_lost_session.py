"""Once the server ends the session, its jobs stop instead of running to the end."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from . import taskflow_worker
from .taskflow_worker import ProtocolError, TaskflowWorker, _serve_taskflow

LEASE: dict[str, Any] = {
    "id": "lease-1",
    "leaseToken": "token",
    "runId": "run-1",
    "type": "tts-synthesis",
    "priority": 3,
    "payload": {
        "operation": "synthesize",
        "artifactId": "1" * 32,
        "request": {"text": "Hello.", "voice": "v"},
    },
}


class LongJob:
    """Runs until it is told to stop."""

    def __init__(self):
        self.started = asyncio.Event()
        self.stopped = False

    async def execute_many(self, operations, *, cancel_events, **_):
        self.started.set()
        await cancel_events[0].wait()
        self.stopped = True
        return [RuntimeError("cancelled")]


class FakeTaskflow(TaskflowWorker):
    def __init__(self, job: LongJob, ended_by: str):
        super().__init__(base_url="http://taskflow.test/taskflow/v1", worker_token="w", worker_id="w")
        self.job, self.ended_by = job, ended_by
        self.leases = [LEASE]
        self.settled: list[dict[str, Any]] = []
        self.joins = 0

    async def join(self, metadata):
        self.joins += 1
        if self.joins == 2:
            raise asyncio.CancelledError  # seen enough: end the serve loop
        self.session_id, self.session_token, self.heartbeat_interval = "session", "token", 0.01

    def _session_over(self, call: str):
        if self.ended_by == call and self.job.started.is_set():
            raise ProtocolError("Worker has not joined", 404, "INVALID_WORKER", scope="session")

    async def heartbeat(self):
        self._session_over("heartbeat")

    async def pull(self, **_):
        await asyncio.sleep(0.01)
        self._session_over("pull")
        leases, self.leases = self.leases, []
        return leases

    async def settle(self, settlements):
        self.settled += settlements
        return [{} for _ in settlements]


@pytest.mark.parametrize("ended_by", ["heartbeat", "pull"])
def test_an_ended_session_stops_its_jobs(monkeypatch, ended_by):
    monkeypatch.setattr(taskflow_worker, "_RECONNECT_BASE_DELAY", 0.0)
    monkeypatch.setattr(taskflow_worker, "_update_pull_task_types", lambda *_: None)

    async def run():
        job = LongJob()
        taskflow = FakeTaskflow(job, ended_by)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(_serve_taskflow(taskflow, job, {}), 5)
        return job, taskflow

    job, taskflow = asyncio.run(run())
    assert job.stopped
    assert taskflow.joins == 2
    assert taskflow.settled == []  # the server already took the lease back
    assert taskflow.active_lease_ids == set()


def test_a_bare_404_keeps_the_jobs():
    async def run():
        taskflow = FakeTaskflow(LongJob(), "heartbeat")
        taskflow.active_lease_ids.add("lease-1")
        taskflow.drop_session_leases(ProtocolError("not found", 404, scope="session"))
        return taskflow.active_lease_ids

    assert asyncio.run(run()) == {"lease-1"}
