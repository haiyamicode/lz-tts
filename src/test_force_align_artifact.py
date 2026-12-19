"""A stored take is timed from the API's artifact store: the force-align task names the take, and the
worker reads it through the lease into the aligner's audio_base64 (the queue carries no clip)."""

from __future__ import annotations

import asyncio
import base64
import time
from pathlib import Path
from typing import Any

import pytest

from .api.server import InferenceOperationError
from .taskflow_worker import _LeaseWork, _stage_lease_inputs


class _FakeTaskflow:
    def __init__(self, files: dict[str, bytes]):
        self.files = files
        self.reads: list[tuple[str, str]] = []

    async def download(self, lease: dict[str, Any], artifact_id: str, destination: Path) -> int:
        self.reads.append((lease["id"], artifact_id))
        if artifact_id not in self.files:
            raise InferenceOperationError(400, f"artifact {artifact_id} does not exist")
        destination.write_bytes(self.files[artifact_id])
        return len(self.files[artifact_id])


def _work(task_type: str, request: dict[str, Any]) -> _LeaseWork:
    return _LeaseWork(
        lease={"id": "lease-1", "leaseToken": "t", "payload": {}},
        operation=task_type,
        request=request,
        task_type=task_type,
        started_at=time.monotonic(),
    )


def test_the_take_is_read_through_the_lease_into_audio_base64():
    take = b"ID3" + bytes(range(256)) * 400  # ~100 KB, over the queue's 64 KB cap
    taskflow = _FakeTaskflow({"a" * 32: take})
    work = _work("force-align", {"audio_artifact_id": "a" * 32, "ssml": "<speak>Hi</speak>", "voice_id": "v"})

    staged = asyncio.run(_stage_lease_inputs(taskflow, work))  # type: ignore[arg-type]

    assert taskflow.reads == [("lease-1", "a" * 32)]
    assert base64.b64decode(staged.request["audio_base64"]) == take
    assert "audio_artifact_id" not in staged.request
    assert staged.request["ssml"] == "<speak>Hi</speak>" and staged.request["voice_id"] == "v"
    assert staged.staged_dir is None  # nothing left on disk


def test_a_missing_take_fails_the_lease():
    taskflow = _FakeTaskflow({})
    with pytest.raises(InferenceOperationError):
        asyncio.run(_stage_lease_inputs(taskflow, _work("force-align", {"audio_artifact_id": "b" * 32, "text": "x"})))  # type: ignore[arg-type]


def test_an_artifact_with_inline_audio_is_refused():
    taskflow = _FakeTaskflow({"c" * 32: b"x"})
    work = _work("force-align", {"audio_artifact_id": "c" * 32, "audio_base64": "eA==", "text": "x"})
    with pytest.raises(InferenceOperationError):
        asyncio.run(_stage_lease_inputs(taskflow, work))  # type: ignore[arg-type]
    assert taskflow.reads == []


def test_inline_audio_is_left_alone():
    taskflow = _FakeTaskflow({})
    work = _work("force-align", {"audio_base64": "eA==", "text": "x"})
    assert asyncio.run(_stage_lease_inputs(taskflow, work)) is work  # type: ignore[arg-type]
    assert taskflow.reads == []
