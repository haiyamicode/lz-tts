"""A worker reports the commit it runs, so a deploy can check every worker took it."""

import asyncio
import subprocess
from pathlib import Path

from .taskflow_worker import TaskflowWorker, running_commit


def _worker(**kwargs) -> TaskflowWorker:
    return TaskflowWorker(base_url="http://taskflow", worker_token="t", worker_id="w", **kwargs)


def test_running_commit_prefers_the_image_commit(monkeypatch, tmp_path):
    monkeypatch.setenv("LZAI_COMMIT", "abc1234")
    assert running_commit(tmp_path) == "abc1234"


def test_running_commit_reads_the_checkout_head(monkeypatch, tmp_path):
    monkeypatch.delenv("LZAI_COMMIT", raising=False)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
         "--allow-empty", "-m", "x"],
        check=True,
    )
    head = subprocess.run(["git", "-C", str(tmp_path), "rev-parse", "HEAD"], capture_output=True,
                          text=True, check=True).stdout.strip()
    assert running_commit(tmp_path) == head


def test_running_commit_is_none_outside_a_checkout(monkeypatch, tmp_path):
    monkeypatch.delenv("LZAI_COMMIT", raising=False)
    assert running_commit(Path(tmp_path) / "missing") is None


class _Response:
    def json(self):
        return {}


def _heartbeat_body(worker: TaskflowWorker) -> dict:
    sent = {}

    async def request(method, path, **kwargs):
        sent.update(kwargs["json"])
        return _Response()

    worker.session_id, worker.session_token = "s", "tok"
    worker._request = request  # type: ignore[method-assign]
    asyncio.run(worker.heartbeat())
    return sent


def test_heartbeat_sends_the_commit_with_the_state():
    worker = _worker(commit="abc1234", reported_state={"loadMode": "all", "pulling": ["lipsync"]})
    assert _heartbeat_body(worker)["state"] == {
        "loadMode": "all", "pulling": ["lipsync"], "commit": "abc1234",
    }


def test_heartbeat_sends_the_commit_before_any_state():
    assert _heartbeat_body(_worker(commit="abc1234"))["state"] == {"commit": "abc1234"}


def test_heartbeat_without_commit_or_state_sends_none():
    assert "state" not in _heartbeat_body(_worker())
