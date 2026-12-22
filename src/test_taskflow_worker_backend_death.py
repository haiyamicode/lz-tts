"""A dead inference backend must not leave its leases renewed by the heartbeat."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from . import taskflow_worker
from .api.worker_common import ChildWorkerDied
from .taskflow_worker import TaskflowWorker, _process_lease, _serve_taskflow


def _lease(number: int) -> dict[str, Any]:
    return {
        "id": f"lease-{number}",
        "leaseToken": "token",
        "runId": f"run-{number}",
        "type": "tts-synthesis",
        "priority": 3,
        "payload": {
            "operation": "synthesize",
            "artifactId": str(number) * 32,
            "request": {"text": "Hello.", "voice": "v"},
        },
    }


class DeadBackend:
    async def execute_many(self, operations, **_):
        raise ChildWorkerDied("voxcpm", "exitcode 1")


class FakeTaskflow(TaskflowWorker):
    def __init__(self):
        super().__init__(base_url="http://taskflow.test/taskflow/v1", worker_token="w", worker_id="w")
        self.joins = 0
        self.leases = [_lease(1), _lease(2)]
        self.active_at_join: list[set[str]] = []

    async def join(self, metadata):
        self.joins += 1
        self.active_at_join.append(set(self.active_lease_ids))
        if self.joins == 2:
            raise asyncio.CancelledError  # seen enough: end the serve loop
        self.session_id, self.session_token = f"session-{self.joins}", "token"

    async def heartbeat(self):
        raise AssertionError("the old session must not be resumed")

    async def pull(self, **_):
        await asyncio.sleep(0)
        leases, self.leases = self.leases, []
        return leases


def test_dead_backend_drops_its_leases():
    taskflow = FakeTaskflow()
    with pytest.raises(ChildWorkerDied):
        asyncio.run(_process_lease(taskflow, DeadBackend(), _lease(1)))
    assert taskflow.active_lease_ids == set()
    assert taskflow.lease_cancel_events == {}


def test_dead_backend_rejoins_as_a_new_session(monkeypatch):
    monkeypatch.setattr(taskflow_worker, "_RECONNECT_BASE_DELAY", 0.0)
    monkeypatch.setattr(taskflow_worker, "_update_pull_task_types", lambda *_: None)
    taskflow = FakeTaskflow()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(asyncio.wait_for(_serve_taskflow(taskflow, DeadBackend(), {}), 20))
    assert taskflow.joins == 2
    assert taskflow.active_at_join == [set(), set()]
