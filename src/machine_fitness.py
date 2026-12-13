"""What a rented machine has shown, on real jobs, that it cannot run.

The machine check (src/machine_check.py) measures a machine before its models download: its disk, its
RAM and the size of its GPU. It cannot tell how fast the machine renders H3, and a machine that passes
can still be useless for it: on 2026-12-13 a SaladCloud RTX 3090 that read its disk at 2.7 GB/s with
62.8 GB of RAM sampled an imagegen at 590-724 s a step (the home 3090: under a second). It stalled on
one avatar's still three times, and every retry went straight back to it while the home box sat idle.

So on a rented replica (``LZAI_MACHINE_CHECK=1``) an H3 job that stalls or runs out its whole budget
marks the machine unfit for H3. The worker stops pulling the H3 task types at once, so the retry goes
to another worker, and the machine check endpoint it serves answers ``fail`` with the job's words, so
maydeploy (``startup.machineCheck.recheckSeconds``) bans the machine and moves the replica. Until then
the machine keeps running what it has not failed at (speech, music). Our own boxes have no other
machine to move to: there a stalled job is retried, as before, and nothing is marked.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Iterable, Mapping
from typing import Any

from .machine_check import result_path

#: The task types the H3 model renders (src/api/server.py ``_render_h3``): one slow machine fails all of them.
H3_TASK_TYPES = frozenset({"imagegen", "videogen", "videogen-chain-decode", "lipsync"})

_lock = threading.Lock()
_unfit: dict[str, str] = {}


def replaceable() -> bool:
    """A rented replica: maydeploy can move it to another machine (its machine check is on)."""
    return os.environ.get("LZAI_MACHINE_CHECK", "0") == "1"


def mark_unfit(task_types: Iterable[str], reason: str) -> bool:
    """Records that this machine cannot run ``task_types``, for ``reason``. True when that is news; on a
    machine that cannot be replaced nothing is recorded (False)."""
    if not replaceable():
        return False
    with _lock:
        new = [task_type for task_type in task_types if task_type not in _unfit]
        for task_type in new:
            _unfit[task_type] = reason
    return bool(new)


def unfit_task_types() -> Mapping[str, str]:
    """The task types this machine has shown it cannot run, each with why."""
    with _lock:
        return dict(_unfit)


def verdict() -> dict[str, Any] | None:
    """The machine check answer the worker serves once it holds the port: ``fail`` once a job showed the
    machine unfit, else the startup check's own verdict; None where no check ran (our own boxes)."""
    with _lock:
        reasons = sorted(set(_unfit.values()))
    if reasons:
        return {"status": "fail", "reason": "; ".join(reasons)}
    if not replaceable():
        return None
    try:
        answer = json.loads(result_path().read_text())
    except (OSError, ValueError):
        return None
    return answer if isinstance(answer, dict) and answer.get("status") in ("pass", "fail") else None


def _reset() -> None:
    """Forgets every mark (tests)."""
    with _lock:
        _unfit.clear()
